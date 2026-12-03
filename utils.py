import os
import torch
import pickle
import random
import numpy as np
from math import ceil
from collections import defaultdict
from torch.utils.data import Dataset
from torchvision import datasets, transforms
import copy

class DatasetSplit(Dataset):

    def __init__(self, dataset, idxs):
        self.dataset = dataset
        self.idxs = idxs
        self.targets = torch.Tensor([self.dataset.targets[idx] for idx in idxs])

    def classes(self):
        return torch.unique(self.targets)

    def __len__(self):
        return len(self.idxs)

    def __getitem__(self, item):
        inp, target = self.dataset[self.idxs[item]]
        return inp, target


def iid_distribute_data(dataset, args, available_idxs=None):
   
    num_agents = int(getattr(args, "num_agents", 1))
    if num_agents <= 1:
        if available_idxs is None:
            return {0: list(range(len(dataset)))}
        return {0: list(map(int, available_idxs))}

    seed = int(getattr(args, "seed", 3407))
    rng = np.random.default_rng(seed)

    if available_idxs is None:
        idxs = np.arange(len(dataset), dtype=np.int64)
    else:
        idxs = np.asarray(list(available_idxs), dtype=np.int64)

    rng.shuffle(idxs)

    # Even split (handles remainder by giving the first few clients +1 sample)
    splits = np.array_split(idxs, num_agents)
    dict_users = defaultdict(list)
    for cid, part in enumerate(splits):
        dict_users[cid] = part.astype(int).tolist()
    return dict_users

def generate_proportions(total_count, num_agents, alpha=1.0):
    proportions = np.random.dirichlet([alpha] * num_agents)
    scaled_proportions = [int(round(p * total_count)) for p in proportions]

    diff = sum(scaled_proportions) - total_count
    if diff > 0:
        for i in range(diff):
            idx = random.randint(0, num_agents - 1)
            scaled_proportions[idx] -= 1
    elif diff < 0:
        for i in range(-diff):
            idx = random.randint(0, num_agents - 1)
            scaled_proportions[idx] += 1

    scaled_proportions = [max(0, p) for p in scaled_proportions]
    random.shuffle(scaled_proportions)
    return scaled_proportionss


def non_iid_distribute_data(dataset, args, available_idxs=None):
   
    num_agents = int(getattr(args, "num_agents", 1))
    num_classes = int(getattr(args, "num_classes", 10))
    alpha = float(getattr(args, "alpha", 0.5))

    if num_agents <= 1:
        if available_idxs is None:
            return {0: list(range(len(dataset)))}
        return {0: list(map(int, available_idxs))}

    seed = int(getattr(args, "seed", 3407))
    rng = np.random.default_rng(seed)

    # Index set
    if available_idxs is None:
        idxs = np.arange(len(dataset), dtype=np.int64)
        targets = np.asarray(dataset.targets, dtype=np.int64)
    else:
        idxs = np.asarray(list(available_idxs), dtype=np.int64)
        targets = np.asarray(dataset.targets, dtype=np.int64)[idxs]

    # Build per-class index lists (in original index space)
    labels_dict = {k: [] for k in range(num_classes)}
    for local_i, y in enumerate(targets):
        y_int = int(y)
        if 0 <= y_int < num_classes:
            labels_dict[y_int].append(int(idxs[local_i]))

    # Retry loop to avoid empty clients (common in small-data / small-alpha settings)
    max_tries = int(getattr(args, "dirichlet_max_tries", 50))
    min_size = 0

    for attempt in range(max_tries):
        dict_users = defaultdict(list)

        for k in range(num_classes):
            idx_k = np.asarray(labels_dict.get(k, []), dtype=np.int64)
            if idx_k.size == 0:
                continue

            rng.shuffle(idx_k)

            # Sample class-wise proportions
            proportions = rng.dirichlet([alpha] * num_agents).astype(np.float64)

            # Convert proportions to split sizes via cumulative cut points
            cut_points = (np.cumsum(proportions) * idx_k.size).astype(int)[:-1]
            splits = np.split(idx_k, cut_points)

            for cid, part in enumerate(splits):
                if part.size:
                    dict_users[cid].extend(part.astype(int).tolist())

        sizes = [len(dict_users[cid]) for cid in range(num_agents)]
        min_size = min(sizes) if sizes else 0
        if min_size > 0:
            break

        # If there are empty clients, resample proportions (advance RNG state)
        # by continuing the loop. To avoid getting stuck, perturb RNG slightly.
        rng = np.random.default_rng(seed + attempt + 1)

    # Final safety: if still empty, move a few samples from the largest clients.
    sizes = [len(dict_users[cid]) for cid in range(num_agents)]
    empty = [cid for cid, sz in enumerate(sizes) if sz == 0]
    if empty:
        donors = sorted(range(num_agents), key=lambda c: len(dict_users[c]), reverse=True)
        for cid in empty:
            for d in donors:
                if len(dict_users[d]) > 1:
                    dict_users[cid].append(dict_users[d].pop())
                    break

    return dict_users


def _weights_to_counts(weights, total_count, min_size=1):
   
    weights = np.asarray(weights, dtype=np.float64)
    if weights.ndim != 1 or weights.size == 0:
        raise ValueError("weights must be a 1-D non-empty array")
    num_agents = int(weights.size)
    if total_count < 0:
        raise ValueError("total_count must be non-negative")

    # If total_count is too small, fall back to allowing zeros.
    if min_size < 0:
        min_size = 0
    if total_count < num_agents * min_size:
        min_size = 0

    alloc_base = total_count - num_agents * min_size
    if alloc_base == 0:
        return np.full(num_agents, min_size, dtype=int)

    wsum = float(weights.sum())
    if wsum <= 0:
        # Uniform split if weights are degenerate.
        base = alloc_base // num_agents
        rem = alloc_base - base * num_agents
        counts = np.full(num_agents, base, dtype=int)
        if rem > 0:
            counts[:rem] += 1
        return counts + min_size

    norm = weights / wsum
    raw = norm * alloc_base
    flo = np.floor(raw).astype(int)
    counts = flo + min_size

    remainder = int(total_count - counts.sum())
    if remainder > 0:
        frac = raw - flo
        order = np.argsort(-frac)  # descending
        for i in range(remainder):
            counts[order[i % num_agents]] += 1
    elif remainder < 0:
        # Remove samples from clients with the largest counts above min_size.
        over = -remainder
        for _ in range(over):
            candidates = np.where(counts > min_size)[0]
            if candidates.size == 0:
                break
            j = candidates[np.argmax(counts[candidates])]
            counts[j] -= 1

    # Final guard: ensure sum matches (best-effort)
    diff = int(total_count - counts.sum())
    if diff != 0:
        # distribute diff uniformly
        step = 1 if diff > 0 else -1
        for i in range(abs(diff)):
            j = i % num_agents
            if step < 0 and counts[j] <= min_size:
                continue
            counts[j] += step
    return counts


def quantity_skew_distribute_data(dataset, args, available_idxs=None):
    
    num_agents = int(getattr(args, "num_agents", 1))
    if num_agents <= 1:
        if available_idxs is None:
            return {0: list(range(len(dataset)))}
        return {0: list(map(int, available_idxs))}

    seed = int(getattr(args, "seed", 3407))
    rng = np.random.default_rng(seed)

    if available_idxs is None:
        idxs = np.arange(len(dataset), dtype=np.int64)
    else:
        idxs = np.asarray(list(available_idxs), dtype=np.int64)

    rng.shuffle(idxs)
    total_count = int(idxs.size)

    mode = str(getattr(args, "qs_mode", "zipf")).lower()
    min_size = int(getattr(args, "qs_min_size", 1))

    if mode == "zipf":
        s = float(getattr(args, "qs_zipf_s", 1.5))
        # np.random.zipf requires a > 1; if s <= 1, behavior is extremely skewed and unstable.
        if s <= 1.0:
            s = 1.01
        weights = rng.zipf(a=s, size=num_agents).astype(np.float64)

    elif mode == "random":
        alpha = float(getattr(args, "qs_random_alpha", 0.1))
        alpha = max(alpha, 1e-6)
        min_frac = float(getattr(args, "qs_min_frac", 0.01))
        max_tries = int(getattr(args, "qs_max_tries", 50))
        weights = None
        for _ in range(max_tries):
            w = rng.dirichlet([alpha] * num_agents).astype(np.float64)
            # Try to ensure there exists at least one "long-tail" client with <= min_frac share.
            if w.min() <= min_frac:
                weights = w
                break
            weights = w
        # Convert probabilities into positive weights (dirichlet already sums to 1)
        weights = np.maximum(weights, 1e-12)

    else:
        raise ValueError(f"Unknown qs_mode: {mode}. Use 'zipf' or 'random'.")

    counts = _weights_to_counts(weights, total_count=total_count, min_size=min_size)

    dict_users = defaultdict(list)
    start = 0
    for cid in range(num_agents):
        c = int(counts[cid])
        if c <= 0:
            dict_users[cid] = []
            continue
        part = idxs[start:start + c]
        dict_users[cid] = part.astype(int).tolist()
        start += c

    # Any leftover indices (due to rounding quirks) are assigned round-robin.
    if start < total_count:
        leftover = idxs[start:]
        for i, idx in enumerate(leftover):
            dict_users[i % num_agents].append(int(idx))

    return dict_users



def get_datasets(data):
    train_dataset, test_dataset = None, None
    data_dir = '../data'

    if data == 'mnist':
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
        train_dataset = datasets.MNIST(data_dir, train=True, download=True, transform = transform)
        test_dataset  = datasets.MNIST(data_dir, train=False,download=True, transform = transform)

    elif data == 'fmnist':
        transform =  transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean=[0.2860], std=[0.3530])])
        train_dataset = datasets.FashionMNIST(data_dir, train=True, download=True, transform=transform)
        test_dataset = datasets.FashionMNIST(data_dir, train=False, download=True, transform=transform)

    elif data == 'cifar10':
        transform_train = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ])

        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ])
        train_dataset = datasets.CIFAR10(data_dir, train=True, download=True, transform=transform_train)
        test_dataset = datasets.CIFAR10(data_dir, train=False, download=True, transform=transform_test)
        train_dataset.targets, test_dataset.targets = torch.LongTensor(train_dataset.targets), torch.LongTensor(test_dataset.targets)

    elif data == 'svhn':
        transform_train = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4377, 0.4438, 0.4728), (0.1980, 0.2010, 0.1970)),])
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4377, 0.4438, 0.4728), (0.1980, 0.2010, 0.1970)), ])
        train_dataset = datasets.SVHN(data_dir, split='train', download=True, transform=transform_train)
        test_dataset = datasets.SVHN(data_dir, split='test', download=True, transform=transform_test)
        train_dataset.targets, test_dataset.targets = torch.LongTensor(train_dataset.labels), torch.LongTensor(
            test_dataset.labels)

    return train_dataset, test_dataset


def get_loss_n_accuracy(model, criterion, data_loader, args):
    model.eval()
    num_classes = args.num_classes
    total_loss, correctly_labeled_samples = 0, 0
    confusion_matrix = torch.zeros(num_classes, num_classes)
    with torch.no_grad():
        for _, (inputs, labels) in enumerate(data_loader):
            inputs, labels = inputs.to(device=args.device, non_blocking=True),\
                labels.to(device=args.device, non_blocking=True)
            outputs = model(inputs)
            avg_minibatch_loss = criterion(outputs, labels)
            total_loss += avg_minibatch_loss.item()*outputs.shape[0]
            _, pred_labels = torch.max(outputs, 1)
            pred_labels = pred_labels.view(-1)
            correctly_labeled_samples += torch.sum(torch.eq(pred_labels, labels)).item()

            for t, p in zip(labels.view(-1), pred_labels.view(-1)):
                confusion_matrix[t.long(), p.long()] += 1

    avg_loss = total_loss / len(data_loader.dataset)
    accuracy = correctly_labeled_samples / len(data_loader.dataset)
    per_class_accuracy = confusion_matrix.diag() / confusion_matrix.sum(1)
    return avg_loss, (accuracy, per_class_accuracy)


def parse_float_list(text):
    values = []
    for item in str(text).split(','):
        item = item.strip()
        if item != '':
            values.append(float(item))
    return values


def get_client_poison_frac(args, agent_idx=-1):
    """Return the poisoning ratio used by the current malicious client.

    This is only used for training-set poisoning. Validation/test poisoning still uses
    poison_all=True and therefore remains fully poisoned for ASR evaluation.
    """
    mode = getattr(args, 'poison_hetero_mode', 'fixed')
    if mode == 'group' and agent_idx >= 0:
        frac_list = parse_float_list(getattr(args, 'poison_frac_list', ''))
        if len(frac_list) == 0:
            return float(args.poison_frac)
        # Malicious client ids are 0,1,...,N_malicious-1 in the current code.
        return float(frac_list[int(agent_idx) % len(frac_list)])
    return float(args.poison_frac)


def poison_dataset(dataset, args, data_idxs=None, poison_all=False, record_poisoned=False, agent_idx=-1):
    poisoned_records = {} if record_poisoned else None

    # Candidate indices depend on poisoning semantics.
    # base_to_target: only poison samples with label==base_class.
    # all_to_one: poison a fraction of ALL non-target samples (label!=target_class).
    if args.data == 'svhn':
        labels = dataset.labels
        if getattr(args, 'poison_mode', 'base_to_target') == 'all_to_one':
            all_idxs = (labels != args.target_class).nonzero()[0].tolist()
        else:
            all_idxs = (labels == args.base_class).nonzero()[0].tolist()
    else:
        targets = dataset.targets
        if getattr(args, 'poison_mode', 'base_to_target') == 'all_to_one':
            all_idxs = (targets != args.target_class).nonzero().flatten().tolist()
        else:
            all_idxs = (targets == args.base_class).nonzero().flatten().tolist()

    if data_idxs is not None:
        # Use array intersection (avoid hash/set) for determinism and to match array-preferred style.
        all_idxs = np.intersect1d(np.array(all_idxs, dtype=np.int64),
                                  np.array(data_idxs, dtype=np.int64)).tolist()

    poison_frac = 1 if poison_all else get_client_poison_frac(args, agent_idx)
    poison_frac = max(0.0, min(1.0, float(poison_frac)))
    poison_idxs = random.sample(all_idxs, ceil(poison_frac * len(all_idxs)))

    for idx in poison_idxs:
        if record_poisoned:
            original_img = dataset.data[idx]
            original_label = dataset.labels[idx] if args.data == 'svhn' else dataset.targets[idx]
            poisoned_records[idx] = (
                original_img.clone() if isinstance(original_img, torch.Tensor) else copy.deepcopy(original_img),
                original_label)

        bd_img = add_trigger(dataset.data[idx], args.data, trigger=args.trigger, agent_idx=agent_idx)
        bd_img = torch.tensor(bd_img) if not isinstance(bd_img, torch.Tensor) else bd_img
        dataset.data[idx] = bd_img

        if args.data == 'svhn':
            dataset.labels[idx] = args.target_class
        else:
            dataset.targets[idx] = args.target_class

    return poisoned_records



def add_trigger(x, dataset='cifar10', trigger='CBA', agent_idx=-1):
    x = np.array(x.squeeze())

    if dataset == 'cifar10':
        if trigger == 'DBA':
            # DBA: a plus sign within the 8x8 bottom-right block [24..31]
            if agent_idx == -1:
                for d in range(0, 3):
                    for i in range(24, 32):
                        x[i, 28][d] = 255
                for d in range(0, 3):
                    for j in range(24, 32):
                        x[28, j][d] = 255
            else:
                if agent_idx % 4 == 0:
                    for d in range(0, 3):
                        for i in range(24, 28):
                            x[i, 28][d] = 255
                elif agent_idx % 4 == 1:
                    for d in range(0, 3):
                        for i in range(28, 32):
                            x[i, 28][d] = 255
                elif agent_idx % 4 == 2:
                    for d in range(0, 3):
                        for j in range(24, 28):
                            x[28, j][d] = 255
                elif agent_idx % 4 == 3:
                    for d in range(0, 3):
                        for j in range(28, 32):
                            x[28, j][d] = 255

        elif trigger == 'CBA':
            # CBA: 8x8 white block at bottom-right [24..31]
            for d in range(0, 3):
                for i in range(24, 32):
                    for j in range(24, 32):
                        x[i, j][d] = 255

    elif dataset == 'svhn':
        if trigger == 'DBA':
            # SVHN is CHW indexing: x[d][i, j]
            if agent_idx == -1:
                for d in range(0, 3):
                    for i in range(24, 32):
                        x[d][i, 28] = 255
                for d in range(0, 3):
                    for j in range(24, 32):
                        x[d][28, j] = 255
            else:
                if agent_idx % 4 == 0:
                    for d in range(0, 3):
                        for i in range(24, 28):
                            x[d][i, 28] = 255
                elif agent_idx % 4 == 1:
                    for d in range(0, 3):
                        for i in range(28, 32):
                            x[d][i, 28] = 255
                elif agent_idx % 4 == 2:
                    for d in range(0, 3):
                        for j in range(24, 28):
                            x[d][28, j] = 255
                elif agent_idx % 4 == 3:
                    for d in range(0, 3):
                        for j in range(28, 32):
                            x[d][28, j] = 255

        elif trigger == 'CBA':
            # CBA: 8x8 white block at bottom-right [24..31]
            for d in range(0, 3):
                for i in range(24, 32):
                    for j in range(24, 32):
                        x[d][i, j] = 255

    elif dataset in ['mnist', 'fmnist']:
        if trigger == 'DBA':
            if agent_idx == -1:
                for i in range(23, 28):
                    x[i, 25] = 255
                for j in range(23, 28):
                    x[25, j] = 255
            else:
                if agent_idx % 2 == 0:
                    for i in range(23, 28):
                        x[i, 25] = 255
                elif agent_idx % 2 == 1:
                    for j in range(23, 28):
                        x[25, j] = 255

        elif trigger == 'CBA':
            for i in range(23, 28):
                for j in range(23, 28):
                    x[i, j] = 255

    return x



def print_exp_details(args):
    print('============================================')
    poison_mode = getattr(args, 'poison_mode', 'base_to_target')
    poison_desc = str(args.poison_frac)
    if getattr(args, 'poison_hetero_mode', 'fixed') == 'group':
        poison_desc = 'group[' + str(getattr(args, 'poison_frac_list', '')) + ']'
    print(f'dataset: {args.data} | poison fraction: {poison_desc} | poison_mode: {poison_mode}')
    print(f'base class: {args.base_class} | target class: {args.target_class}')
    print(f'train rounds: {args.train_rounds} | batch size: {args.bs}')
    print(f'number agents: {args.num_agents} | backdoor fraction: {args.backdoor_frac}')
    print(f'trigger: {args.trigger} | distribution: {args.data_distribution}({args.alpha})')
    print(f'attack: {args.attack} | defense: {args.defense}')
    if getattr(args, 'defense', '') == 'FLAB' and getattr(args, 'anc', False):
        print(f'GDC: enabled | anchor_ratio: {getattr(args, "anc_ratio", 0.05)}')
    print('===========================================')
