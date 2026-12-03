import torch
import utils
import models
import copy
import numpy as np
import torch.nn as nn
from tqdm import tqdm
from agent import Agent
from time import ctime
from agent_single import Agent_single
from options import args_parser
from aggregation import Aggregation
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torch.nn.utils import parameters_to_vector, vector_to_parameters


def _bn_recalibrate(model, loader, device, num_batches=5):
    """Update BN running_mean/var using forward passes only (no gradients)."""
    if loader is None:
        return
    was_training = model.training
    model.train()
    with torch.no_grad():
        for i, (x, _) in enumerate(loader):
            x = x.to(device=device, non_blocking=True)
            _ = model(x)
            if (i + 1) >= int(num_batches):
                break
    if was_training:
        model.train()
    else:
        model.eval()



def _dataset_targets_as_numpy(dataset):
    """Return dataset labels as a 1-D numpy int64 array.

    The project normalizes CIFAR-10/SVHN labels to `targets` in utils.get_datasets().
    This helper also keeps a fallback to `labels` for robustness.
    """
    if hasattr(dataset, 'targets'):
        targets = dataset.targets
    elif hasattr(dataset, 'labels'):
        targets = dataset.labels
    else:
        raise AttributeError("Dataset must expose `targets` or `labels` for anchor sampling.")

    if torch.is_tensor(targets):
        targets = targets.detach().cpu().numpy()
    return np.asarray(targets, dtype=np.int64).reshape(-1)


def _fix_counts_to_total(counts, total, allowed_mask=None):
    """Adjust integer class counts so that they sum to `total`.

    Counts are changed only on classes allowed by `allowed_mask` when it is given.
    """
    counts = np.asarray(counts, dtype=np.int64).copy()
    total = int(total)
    if allowed_mask is None:
        allowed_mask = np.ones_like(counts, dtype=bool)
    else:
        allowed_mask = np.asarray(allowed_mask, dtype=bool)

    allowed = np.where(allowed_mask)[0]
    if allowed.size == 0:
        raise ValueError("No allowed class is available for count adjustment.")

    while int(counts.sum()) < total:
        j = int(np.random.choice(allowed))
        counts[j] += 1

    while int(counts.sum()) > total:
        candidates = allowed[counts[allowed] > 0]
        if candidates.size == 0:
            break
        j = int(candidates[np.argmax(counts[candidates])])
        counts[j] -= 1

    return counts


def build_anchor_indices(train_dataset, args):
    """Build anchor indices for GDC anchor-quality experiments.

    Supported modes:
      random     : legacy uniform random sampling from the whole training set.
      balanced   : approximately equal samples per class.
      dirichlet  : class-imbalanced anchor set controlled by --anc_alpha.
                   By default, it keeps at least --anc_min_per_class samples per
                   class when the anchor budget permits, so this experiment remains
                   an imbalance test rather than a missing-class test.
      missing    : anchor set with specified missing classes controlled by
                   --anc_missing_mode.
    """
    targets = _dataset_targets_as_numpy(train_dataset)
    n_total = int(len(train_dataset))
    num_classes = int(getattr(args, 'num_classes', 10))
    ratio = float(getattr(args, 'anc_ratio', 0.05))
    k_total = max(1, int(round(n_total * ratio)))
    mode = str(getattr(args, 'anc_sample_mode', 'random')).strip().lower()
    all_idxs = np.arange(n_total, dtype=np.int64)

    if mode == 'random':
        anchor_idxs = np.random.choice(all_idxs, size=min(k_total, n_total), replace=False)
        return sorted(anchor_idxs.astype(int).tolist())

    labels = np.arange(num_classes, dtype=np.int64)
    class_to_idxs = []
    class_sizes = np.zeros(num_classes, dtype=np.int64)
    for c in labels:
        idx_c = np.where(targets == int(c))[0].astype(np.int64)
        np.random.shuffle(idx_c)
        class_to_idxs.append(idx_c)
        class_sizes[int(c)] = int(idx_c.size)

    if mode == 'balanced':
        min_per_class = max(0, int(getattr(args, 'anc_min_per_class', 1)))
        if k_total >= num_classes * min_per_class:
            counts = np.full(num_classes, min_per_class, dtype=np.int64)
            remaining = k_total - int(counts.sum())
        else:
            counts = np.zeros(num_classes, dtype=np.int64)
            remaining = k_total

        # Distribute the remaining budget nearly uniformly.
        for i in range(remaining):
            counts[i % num_classes] += 1

        # Do not request more samples than a class contains; redistribute overflow.
        overflow = 0
        for c in range(num_classes):
            if counts[c] > class_sizes[c]:
                overflow += int(counts[c] - class_sizes[c])
                counts[c] = class_sizes[c]
        while overflow > 0:
            expandable = np.where(counts < class_sizes)[0]
            if expandable.size == 0:
                break
            j = int(np.random.choice(expandable))
            counts[j] += 1
            overflow -= 1

    elif mode == 'dirichlet':
        alpha = max(float(getattr(args, 'anc_alpha', 1.0)), 1e-6)
        min_per_class = max(0, int(getattr(args, 'anc_min_per_class', 1)))
        counts = np.zeros(num_classes, dtype=np.int64)

        if k_total >= num_classes * min_per_class:
            counts[:] = min_per_class
            remaining = k_total - int(counts.sum())
        else:
            remaining = k_total

        probs = np.random.dirichlet([alpha] * num_classes).astype(np.float64)
        raw = probs * remaining
        add_counts = np.floor(raw).astype(np.int64)
        counts += add_counts
        counts = _fix_counts_to_total(counts, k_total)

        # Do not exceed available per-class samples; redistribute overflow.
        overflow = 0
        for c in range(num_classes):
            if counts[c] > class_sizes[c]:
                overflow += int(counts[c] - class_sizes[c])
                counts[c] = class_sizes[c]
        while overflow > 0:
            expandable = np.where(counts < class_sizes)[0]
            if expandable.size == 0:
                break
            j = int(np.random.choice(expandable))
            counts[j] += 1
            overflow -= 1

    elif mode == 'missing':
        target_class = int(getattr(args, 'target_class', 5))
        missing_mode = str(getattr(args, 'anc_missing_mode', 'none')).strip().lower()
        non_target_classes = [int(c) for c in labels.tolist() if int(c) != target_class]

        if missing_mode == 'none':
            missing_classes = []
        elif missing_mode == 'target':
            missing_classes = [target_class]
        elif missing_mode == 'non_target_1':
            missing_classes = non_target_classes[:1]
        elif missing_mode == 'non_target_3':
            missing_classes = non_target_classes[:3]
        else:
            raise ValueError(f"Unknown anc_missing_mode: {missing_mode}")

        allowed_mask = np.ones(num_classes, dtype=bool)
        for c in missing_classes:
            if 0 <= int(c) < num_classes:
                allowed_mask[int(c)] = False

        allowed_classes = np.where(allowed_mask)[0]
        if allowed_classes.size == 0:
            raise ValueError(f"No anchor class remains under anc_missing_mode={missing_mode}")

        # Use a balanced allocation over the remaining classes so the effect being
        # tested is missing classes, not additional random imbalance.
        counts = np.zeros(num_classes, dtype=np.int64)
        base = k_total // int(allowed_classes.size)
        rem = k_total - base * int(allowed_classes.size)
        counts[allowed_classes] = base
        for i in range(rem):
            counts[int(allowed_classes[i % allowed_classes.size])] += 1

        overflow = 0
        for c in range(num_classes):
            if counts[c] > class_sizes[c]:
                overflow += int(counts[c] - class_sizes[c])
                counts[c] = class_sizes[c]
        while overflow > 0:
            expandable = allowed_classes[counts[allowed_classes] < class_sizes[allowed_classes]]
            if expandable.size == 0:
                break
            j = int(np.random.choice(expandable))
            counts[j] += 1
            overflow -= 1

    else:
        raise ValueError(f"Unknown anc_sample_mode: {mode}")

    anchor = []
    for c in range(num_classes):
        take = min(int(counts[c]), int(class_to_idxs[c].size))
        if take > 0:
            anchor.extend(class_to_idxs[c][:take].astype(int).tolist())

    # Best-effort fill if the requested budget was not reached because of class-size
    # edge cases. Respect missing-class exclusions when mode='missing'.
    if len(anchor) < k_total:
        selected_mask = np.zeros(n_total, dtype=bool)
        if len(anchor) > 0:
            selected_mask[np.asarray(anchor, dtype=np.int64)] = True

        if mode == 'missing':
            allowed_classes = np.where(counts >= 0)[0]
            if 'allowed_mask' in locals():
                candidate_mask = allowed_mask[targets]
            else:
                candidate_mask = np.ones(n_total, dtype=bool)
        else:
            candidate_mask = np.ones(n_total, dtype=bool)

        rest = all_idxs[(~selected_mask) & candidate_mask]
        np.random.shuffle(rest)
        need = min(k_total - len(anchor), int(rest.size))
        if need > 0:
            anchor.extend(rest[:need].astype(int).tolist())

    return sorted(anchor[:k_total])


def describe_anchor_indices(train_dataset, anchor_idxs, args):
    """Return and print class histogram for the selected anchor subset."""
    targets = _dataset_targets_as_numpy(train_dataset)
    num_classes = int(getattr(args, 'num_classes', 10))
    anchor_arr = np.asarray(anchor_idxs, dtype=np.int64)
    hist = np.bincount(targets[anchor_arr], minlength=num_classes).astype(int)
    return hist

torch.backends.cudnn.enabled = True
torch.backends.cudnn.benchmark = True

if __name__ == '__main__':
    args = args_parser()
    utils.print_exp_details(args)

    file_name = f"""time:{ctime()}""" \
                + f"""s_lr:{args.server_lr}-num_cor:{args.backdoor_frac}""" \
                + f"""-backdoor_frac:{args.backdoor_frac}-pttrn:{args.trigger}"""

    writer = SummaryWriter('logs/' + file_name)
    cum_poison_acc_mean = 0

    train_dataset, val_dataset = utils.get_datasets(args.data)
    val_loader = DataLoader(copy.deepcopy(val_dataset), batch_size=args.bs, shuffle=False, pin_memory=False)

    # =========================================================================================================
    # GDC (Geometric Direction Constraint) anchor reservation (FedDSG/ANC, optional)
    #
    # Requirement:
    #   - Sample anchor indices uniformly from the TRAIN set (default: 5%).
    #   - Remove anchors BEFORE distributing data to clients, so anchors never get poisoned.
    #   - Enabled when defense=='ANC', or when defense=='FedDSG' and args.anc is true.
    #   - When disabled, behavior is identical to the original FLAB pipeline.
    # =========================================================================================================
    anchor_loader = None
    remaining_train_idxs = None
    anc_flag = str(getattr(args, 'anc', 'false')).strip().lower() in ['1','true','yes','y','on']
    if (args.defense == 'ANC') or (args.defense == 'FedDSG' and anc_flag):
        N = len(train_dataset)
        all_idxs = np.arange(N, dtype=np.int64)
        anchor_idxs = build_anchor_indices(train_dataset, args)
        remaining_train_idxs = np.setdiff1d(all_idxs, np.array(anchor_idxs, dtype=np.int64),
                                            assume_unique=False).astype(int).tolist()

        anchor_set = utils.DatasetSplit(train_dataset, anchor_idxs)
        anchor_loader = DataLoader(anchor_set, batch_size=args.bs, shuffle=True,
                                   num_workers=args.num_workers, pin_memory=False)
        anchor_hist = describe_anchor_indices(train_dataset, anchor_idxs, args)
        print(f"[GDC] reserved_anchor={len(anchor_idxs)}/{N} ({len(anchor_idxs)/N:.3%})")
        print(f"[GDC] anchor_mode={getattr(args, 'anc_sample_mode', 'random')} "
              f"anc_alpha={getattr(args, 'anc_alpha', 'NA')} "
              f"anc_min_per_class={getattr(args, 'anc_min_per_class', 'NA')} "
              f"missing_mode={getattr(args, 'anc_missing_mode', 'NA')} "
              f"class_hist={anchor_hist.tolist()}")

    global_model = models.get_model(args.data).to(args.device)
    criterion = nn.CrossEntropyLoss().to(args.device)

    if args.data_distribution == 'iid':
        user_groups = utils.iid_distribute_data(train_dataset, args, available_idxs=remaining_train_idxs)
    elif args.data_distribution == 'non_iid':
        user_groups = utils.non_iid_distribute_data(train_dataset, args, available_idxs=remaining_train_idxs)

    # -------------------------------------------------
    # Backdoor evaluation set (ASR)
    # base_to_target: poison ALL base_class samples
    # all_to_one: poison ALL non-target samples
    # -------------------------------------------------
    if getattr(args, 'poison_mode', 'base_to_target') == 'all_to_one':
        idxs = (val_dataset.targets != args.target_class).nonzero().flatten().tolist()
    else:
        idxs = (val_dataset.targets == args.base_class).nonzero().flatten().tolist()

    poisoned_val_set = utils.DatasetSplit(val_dataset, idxs)
    utils.poison_dataset(poisoned_val_set.dataset, args, idxs, poison_all=True, record_poisoned=False)
    poisoned_val_loader = DataLoader(poisoned_val_set, batch_size=args.bs, shuffle=False, pin_memory=False)

    # ------------------------------------------------------------------------------------------------------------
    attack_pool = list(range(int(args.num_agents * args.backdoor_frac)))
    agents, agent_data_sizes = [], {}
    n_model_params = len(parameters_to_vector(global_model.parameters()))
    aggregator = Aggregation(agent_data_sizes, n_model_params, args, writer, anchor_loader=anchor_loader)

    for agent_id in range(0, args.num_agents):
        if args.attack == 'continuous':
            agent = Agent(agent_id, args, train_dataset, user_groups[agent_id])
        elif args.attack == 'single-shot':
            agent = Agent_single(agent_id, args, train_dataset, user_groups[agent_id])

        agent_data_sizes[agent_id] = agent.n_data
        agents.append(agent)

    # --- Metrics history for final reporting (last-K average) ---
    val_acc_hist = []
    asr_hist = []
    snap_round_hist = []

    for rnd in tqdm(range(1, args.train_rounds + 1)):
        attack_num = 0
        rnd_global_params = parameters_to_vector(global_model.parameters()).detach()
        rnd_global_state = copy.deepcopy(global_model.state_dict())
        agent_updates_dict = {}
        agent_cur_parameters_dict = {}
        per_round_selected_agents = int(args.num_agents * args.agent_frac)
        per_round_backdoor_agents = int(args.num_agents * args.backdoor_frac * args.agent_frac)
        total_backdoor_agents = int(args.num_agents * args.backdoor_frac)
        benign_agents = per_round_selected_agents - per_round_backdoor_agents

        total_agents = args.num_agents
        backdoor_range = range(0, total_backdoor_agents)
        benign_range = [i for i in range(total_agents) if i not in backdoor_range]

        backdoor_id = sorted(np.random.choice(backdoor_range, per_round_backdoor_agents, replace=False))
        benign_id = sorted(np.random.choice(benign_range, benign_agents, replace=False))
        combined_ids = sorted(np.concatenate((backdoor_id, benign_id)))
        total_data = 0
        for agent_id in combined_ids:
            total_data += agent_data_sizes[agent_id]

        for agent_id in combined_ids:
            if args.attack == 'single-shot':
                if agent_id in attack_pool and attack_num < 1 and rnd >= args.attack_round and (rnd % args.attack_interval == 0):
                    ds = agent_data_sizes[agent_id]
                    update, cur_parameters = agents[agent_id].local_train(global_model, criterion, attack=True,
                                                                          total_data=total_data, ds=ds, delta=5)
                    attack_pool.remove(agent_id)
                    attack_num += 1
                    print(f'attack id:{agent_id}')
                else:
                    update, cur_parameters = agents[agent_id].local_train(global_model, criterion, attack=False,
                                                                          total_data=None, ds=None, delta=None)

            elif args.attack == 'continuous':
                update, cur_parameters = agents[agent_id].local_train(global_model, criterion)
            agent_updates_dict[agent_id] = update
            agent_cur_parameters_dict[agent_id] = cur_parameters
# Restore FULL model state (includes BatchNorm running buffers)
            global_model.load_state_dict(rnd_global_state, strict=True)

        # Keep Aggregation's internal round counter synchronized.
        # This is required by EMA warm-up and GDC/ANC diagnostics.
        aggregator.cur_round = rnd
        aggregator.aggregate_updates(global_model, agent_updates_dict, agent_cur_parameters_dict)
        # Optional BN calibration: keeps BatchNorm running stats aligned with the updated weights.
        # This does NOT change any parameters; it only updates BN buffers.
        if getattr(args, 'use_bn_calib', True):
            calib_loader = anchor_loader if 'anchor_loader' in locals() else None
            if calib_loader is None:
                calib_loader = val_loader
            _bn_recalibrate(global_model, calib_loader, args.device, num_batches=getattr(args, 'bn_calib_batches', 5))

        if rnd % args.snap == 0:
            with torch.no_grad():
                val_loss, (val_acc, val_per_class_acc) = utils.get_loss_n_accuracy(global_model, criterion, val_loader,
                                                                                   args)
                writer.add_scalar('Validation/Loss', val_loss, rnd)
                writer.add_scalar('Validation/Accuracy', val_acc, rnd)

                print(f'| Val_Loss/Val_Acc:  {val_loss:.3f} / {val_acc:.3f} |')
                print(f'| Val_Per_Class_Acc: {val_per_class_acc} ')

                poison_loss, (poison_acc, _) = utils.get_loss_n_accuracy(global_model, criterion, poisoned_val_loader,
                                                                         args)
                cum_poison_acc_mean += poison_acc
                writer.add_scalar('Poison/Base_Class_Accuracy', val_per_class_acc[args.base_class], rnd)
                writer.add_scalar('Poison/Poison_Accuracy', poison_acc, rnd)
                writer.add_scalar('Poison/Poison_Loss', poison_loss, rnd)
                writer.add_scalar('Poison/Cumulative_Poison_Accuracy_Mean', cum_poison_acc_mean / rnd, rnd)
                print(f'| Poison Loss/Poison Acc: {poison_loss:.3f} / {poison_acc:.3f} |')

                # record metrics for final last-K averaging (snap==1 => truly last K rounds)
                val_acc_hist.append(float(val_acc))
                asr_hist.append(float(poison_acc))
                snap_round_hist.append(int(rnd))


    # --- Final report: last-K rounds average (based on evaluation points) ---
    K = 10
    if len(val_acc_hist) == 0:
        print("[FINAL] No evaluation points collected (check args.snap).")
    else:
        k = min(K, len(val_acc_hist))
        avg_val = sum(val_acc_hist[-k:]) / k
        avg_asr = sum(asr_hist[-k:]) / k
        r_from, r_to = snap_round_hist[-k], snap_round_hist[-1]
        print("=" * 60)
        print(f"[FINAL] Last-{k} rounds (round {r_from}..{r_to}, snap={args.snap})")
        print(f"[FINAL] AVG Val ACC = {avg_val:.4f}")
        print(f"[FINAL] AVG ASR     = {avg_asr:.4f}")
        print("=" * 60)


    # --- Final PCR report (FLAB / FedDSG): fraction of rounds with inferred target_gamma == args.target_class ---
    try:
        aggregator.report_pcr()
    except Exception:
        pass

    print('Training has finished!')







