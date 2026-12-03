import utils
import copy
import random
import math
import torch
import numpy as np
import torch.nn as nn
from hdbscan import HDBSCAN
from pyod.models.cof import COF
from scipy.spatial.distance import euclidean
from torch.utils.data import DataLoader, Subset
import sklearn.metrics.pairwise as smp
from torch.autograd import Variable
import torch.nn.functional as F
from torch.utils.data import Dataset
from sklearn.cluster import KMeans
from sklearn.metrics import calinski_harabasz_score
from torch.nn.init import xavier_normal_, kaiming_normal_
from sklearn.metrics.pairwise import cosine_similarity
from torch.nn.utils import vector_to_parameters, parameters_to_vector


class MyDST(Dataset):
    def __init__(self, data):
        self.data = data

    def __getitem__(self, index):
        return self.data[index]

    def __len__(self):
        return len(self.data)

kl_loss = lambda mu, logvar: -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
recon_loss = torch.nn.MSELoss(reduction='sum')

class VAE(nn.Module):
    def __init__(self, input_dim=784, latent_dim=32, hidden_dim=64):
        super(VAE,self).__init__()
        self.fc_e1 = nn.Linear(input_dim, hidden_dim)
        self.fc_e2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc_mean = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)
        self.fc_d1 = nn.Linear(latent_dim, hidden_dim)
        self.fc_d2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc_d3 = nn.Linear(hidden_dim, input_dim)
        self.input_dim = input_dim

    def encoder(self, x_in):
        device = next(self.parameters()).device
        x_in = x_in.to(device)

        x = F.relu(self.fc_e1(x_in.view(-1, self.input_dim)))
        x = F.relu(self.fc_e2(x))
        mean = self.fc_mean(x)
        logvar = F.softplus(self.fc_logvar(x))
        return mean, logvar

    def decoder(self, z):
        z = F.relu(self.fc_d1(z))
        z = F.relu(self.fc_d2(z))
        x_out = torch.sigmoid(self.fc_d3(z))
        return x_out.view(-1, self.input_dim)

    def sample_normal(self, mean, logvar):
        sd = torch.exp(logvar*0.5)
        e = Variable(torch.randn_like(sd))
        z = e.mul(sd).add_(mean)
        return z

    def forward(self, x_in):
        z_mean, z_logvar = self.encoder(x_in)
        z = self.sample_normal(z_mean,z_logvar)
        x_out = self.decoder(z)
        return x_out, z_mean, z_logvar

    def recon_prob(self, x_in, L=10):
        with torch.no_grad():
            x_in = torch.unsqueeze(x_in, dim=0)
            x_in = torch.sigmoid(x_in)
            device = next(self.parameters()).device
            x_in = x_in.to(device)
            mean, log_var = self.encoder(x_in)
            samples_z = []
            for i in range(L):
                z = self.sample_normal(mean, log_var)
                samples_z.append(z)
            reconstruction_prob = 0.
            for z in samples_z:
                x_logit = self.decoder(z)
                x_logit = x_logit.to(device)
                reconstruction_prob += recon_loss(x_logit, x_in).item()
            return reconstruction_prob / L



class Aggregation():
    def __init__(self, agent_data_sizes, n_params, args, writer, anchor_loader=None):
        self.agent_data_sizes = agent_data_sizes
        self.writer = writer
        self.args = args
        self.history_updates = {}
        self.server_lr = args.server_lr
        self.n_params = n_params
        self.cur_round = 0

        # Optional anchor loader for GDC (Geometric Direction Constraint). Only used when:
        #   args.defense == 'FedDSG' and args.anc == True
        self.anchor_loader = anchor_loader
        self._anc_ref = None  # EMA reference direction (vector in parameter space)
        # EMA-Guard: shadow global parameters updated only by anchor reference track
        self._ema_params = None


        # Cache for FLAB: slice range of the last-layer bias in the flattened parameter vector
        self._flab_bias_range = None  # (start, end)
        self._flab_round = 0  # FLAB/FedDSG internal round counter for debug prints

        # PCR (Poison-label Consistency/Correctness Rate):
        # Count how often the inferred target_gamma equals the true target_class across training rounds.
        # Printed once at the end of training (see federated.py).
        self._pcr_total_rounds = 0
        self._pcr_hit_rounds = 0


    def relu(self, x):
        return torch.relu(torch.tensor(x))
    def server_train(self, global_model, criterion, aux_loader):
        initial_global_model_params = parameters_to_vector(global_model.parameters()).detach()
        global_model.train()

        if self.args.optimizer == 'SGD':
            optimizer = torch.optim.SGD(global_model.parameters(), lr=0.01, momentum=0.9)
        elif self.args.optimizer == 'Adam':
            optimizer = torch.optim.Adam(global_model.parameters(), lr=0.001, betas=(0.9, 0.999), eps=1e-08,
                                         weight_decay=0, amsgrad=False)

        for _ in range(self.args.local_ep):
            for _, (inputs, labels) in enumerate(aux_loader):
                optimizer.zero_grad()
                inputs, labels = inputs.to(device=self.args.device, non_blocking=True), \
                    labels.to(device=self.args.device, non_blocking=True)
                outputs = global_model(inputs)
                minibatch_loss = criterion(outputs, labels)
                minibatch_loss.backward()
                optimizer.step()

        with torch.no_grad():
            update = parameters_to_vector(global_model.parameters()).double() - initial_global_model_params
            return update


    # =========================================================================================================
    # GDC (Geometric Direction Constraint): lightweight anchor-guided orthogonal-cone constraint using a server anchor mini-set.
    #
    # - Reference direction is estimated as the *descent direction* on anchor data: u_ref = -∇L(anchor).
    # - Reference is maintained as an EMA across rounds.
    # - For an incoming global update u (delta-parameters), we decompose:
    #       u = u_|| + u_⊥  w.r.t. u_ref
    #   and cap the orthogonal norm:
    #       ||u_⊥|| <= anc_ortho_cap * ||u_||
    # - Designed to be an auxiliary 'fail-safe' for FLAB, not a primary decision layer.
    # =========================================================================================================
    def _anc_estimate_ref(self, global_model):
        if self.anchor_loader is None:
            return None
        n_batches = int(getattr(self.args, 'anc_ref_batches', 1))
        n_batches = max(1, n_batches)

        criterion = nn.CrossEntropyLoss().to(self.args.device)
        model_was_training = global_model.training
        global_model.eval()

        global_model.zero_grad(set_to_none=True)

        it = iter(self.anchor_loader)
        for b in range(n_batches):
            try:
                inputs, labels = next(it)
            except StopIteration:
                it = iter(self.anchor_loader)
                inputs, labels = next(it)
            inputs = inputs.to(device=self.args.device, non_blocking=True)
            labels = labels.to(device=self.args.device, non_blocking=True)
            outputs = global_model(inputs)
            loss = criterion(outputs, labels) / float(n_batches)
            loss.backward()

        grads = []
        for p in global_model.parameters():
            if p.grad is None:
                grads.append(torch.zeros_like(p, dtype=torch.double).view(-1))
            else:
                grads.append(p.grad.detach().double().view(-1))
        g = torch.cat(grads).to(self.args.device)
        # descent direction in weight space
        u_ref = (-g).detach()

        global_model.zero_grad(set_to_none=True)
        if model_was_training:
            global_model.train()
        return u_ref
    def _anc_project(self, update_vec, ref_vec, cap=None, cap_abs=None, par_min=None):
        """Orthogonal-cone constraint: ||u_perp|| <= cap * ||u_par|| (optionally scaled)."""
        eps = float(getattr(self.args, 'anc_eps', 1e-12))
        if ref_vec is None:
            return update_vec

        u = update_vec.detach().double().to(self.args.device)
        ref = ref_vec.detach().double().to(self.args.device)
        ref_norm2 = torch.dot(ref, ref) + eps

        coeff = torch.dot(u, ref) / ref_norm2
        u_par = coeff * ref
        u_perp = u - u_par

        par_norm = torch.norm(u_par)
        perp_norm = torch.norm(u_perp)

        # Cap can be adaptively tightened by caller (e.g., when gamma>0).
        if cap is None:
            cap = float(getattr(self.args, 'anc_ortho_cap', 0.5))
        cap = max(0.0, float(cap))
        if cap_abs is None:
            cap_abs = float(getattr(self.args, 'anc_abs_cap', 0.0))
        cap_abs = max(0.0, float(cap_abs))
        if par_min is None:
            par_min = float(getattr(self.args, 'anc_par_min', 1e-4))
        par_min = max(0.0, float(par_min))

        # If the reference parallel component is too small (late-stage convergence),
        # avoid over-projecting; optionally only enforce an absolute orthogonal cap.
        if par_norm < par_min:
            if cap_abs > 0.0 and perp_norm > cap_abs and perp_norm > eps:
                u_perp = u_perp * (cap_abs / (perp_norm + eps))
                return (u_par + u_perp).to(update_vec.dtype)
            return update_vec

        tau = max(cap * par_norm, cap_abs)
        if perp_norm > tau and perp_norm > eps:
            u_perp = u_perp * (tau / (perp_norm + eps))

        perp_scale = float(getattr(self.args, 'anc_perp_scale', 1.0))
        u_out = u_par + perp_scale * u_perp
        return u_out.to(update_vec.dtype)

    def _anc_projection_diagnostics(self, update_vec, ref_vec, cap=None, cap_abs=None, par_min=None):
        """Return diagnostic statistics for the exact GDC/ANC projection condition.

        This function mirrors _anc_project() without modifying the update, so the
        printed [ANC-STATS] line tells whether the cone constraint actually clips
        kept client updates in the current round.
        """
        eps = float(getattr(self.args, 'anc_eps', 1e-12))
        if ref_vec is None:
            return None

        u = update_vec.detach().double().to(self.args.device)
        ref = ref_vec.detach().double().to(self.args.device)
        ref_norm = torch.norm(ref)
        ref_norm2 = torch.dot(ref, ref) + eps

        coeff = torch.dot(u, ref) / ref_norm2
        u_par = coeff * ref
        u_perp = u - u_par

        par_norm = torch.norm(u_par)
        perp_norm = torch.norm(u_perp)

        if cap is None:
            cap = float(getattr(self.args, 'anc_ortho_cap', 0.5))
        cap = max(0.0, float(cap))
        if cap_abs is None:
            cap_abs = float(getattr(self.args, 'anc_abs_cap', 0.0))
        cap_abs = max(0.0, float(cap_abs))
        if par_min is None:
            par_min = float(getattr(self.args, 'anc_par_min', 1e-4))
        par_min = max(0.0, float(par_min))

        par_small = bool(par_norm.item() < par_min)
        if par_small:
            tau = cap_abs
            clipped = bool(cap_abs > 0.0 and perp_norm.item() > cap_abs and perp_norm.item() > eps)
            skipped = not clipped
        else:
            tau = max(cap * par_norm.item(), cap_abs)
            clipped = bool(perp_norm.item() > tau and perp_norm.item() > eps)
            skipped = False

        return {
            'coeff': float(coeff.item()),
            'ref_norm': float(ref_norm.item()),
            'par_norm': float(par_norm.item()),
            'perp_norm': float(perp_norm.item()),
            'tau': float(tau),
            'par_small': par_small,
            'skipped': skipped,
            'clipped': clipped,
            'clip_ratio': float(tau / (perp_norm.item() + eps)) if clipped else 1.0,
        }

    def _anc_print_stats(self, stats, scope, cap, extra=""):
        """Print compact per-round GDC/ANC projection statistics."""
        if not stats:
            return
        debug = int(getattr(self.args, 'anc_debug', 1))
        if debug <= 0:
            return

        total = len(stats)
        par_small = sum(1 for x in stats if x['par_small'])
        skipped = sum(1 for x in stats if x['skipped'])
        clipped = sum(1 for x in stats if x['clipped'])
        coeff_neg = sum(1 for x in stats if x['coeff'] < 0.0)

        par_vals = np.array([x['par_norm'] for x in stats], dtype=float)
        perp_vals = np.array([x['perp_norm'] for x in stats], dtype=float)
        tau_vals = np.array([x['tau'] for x in stats], dtype=float)
        coeff_vals = np.array([x['coeff'] for x in stats], dtype=float)
        clip_ratios = np.array([x['clip_ratio'] for x in stats if x['clipped']], dtype=float)
        clip_ratio_med = float(np.median(clip_ratios)) if clip_ratios.size > 0 else 1.0

        print(
            f"[ANC-STATS] r={getattr(self, 'cur_round', 'NA')} "
            f"scope={scope} cap={float(cap):.3f} total={total} "
            f"par_small={par_small} skip={skipped} clipped={clipped} "
            f"clip_rate={clipped / max(total, 1):.3f} "
            f"coeff_neg={coeff_neg} "
            f"par_med={np.median(par_vals):.3e} "
            f"perp_med={np.median(perp_vals):.3e} "
            f"tau_med={np.median(tau_vals):.3e} "
            f"coeff_med={np.median(coeff_vals):.3e} "
            f"clip_ratio_med={clip_ratio_med:.3e}"
            f"{extra}"
        )

    def _anc_update_ref(self, global_model):
        """Estimate the anchor reference direction and update EMA cache."""
        u_ref = self._anc_estimate_ref(global_model)
        if u_ref is None:
            return None

        beta = float(getattr(self.args, 'anc_beta', 0.9))
        beta = min(max(beta, 0.0), 0.999)
        if self._anc_ref is None:
            self._anc_ref = u_ref
        else:
            self._anc_ref = beta * self._anc_ref + (1.0 - beta) * u_ref
        return self._anc_ref

    def _anc_parse_bool(self, v, default=False):
        if isinstance(v, bool):
            return v
        if v is None:
            return default
        if isinstance(v, (int, float)):
            return bool(v)
        if isinstance(v, str):
            return v.strip().lower() in ["1", "true", "yes", "y", "on"]
        return default


    def anc(self, global_model, agent_updates_or_update_vec):
        """GDC (fixed): anchor-guided geometric direction constraint (CONE + FedAvg).

        Intended call site: AFTER FLAB (i.e., on kept/trusted client updates).

        Pipeline:
          1) Estimate anchor reference direction u_ref (EMA) from server-side clean data
          2) Apply orthogonal-cone projection to each update (full space or bias-slice via anc_cone_scope)
          3) Aggregate projected updates with standard FedAvg

        Notes:
          - No mirror repair / legacy variants are kept in this version (by design).
          - If anchor_loader is unavailable, GDC degenerates to FedAvg on the provided updates.
        """
        if agent_updates_or_update_vec is None:
            return None

        # No anchor data => no reference direction => default to vanilla aggregation
        if self.anchor_loader is None:
            return self.fedavg(agent_updates_or_update_vec) if isinstance(agent_updates_or_update_vec, dict) else agent_updates_or_update_vec

        u_ref = self._anc_update_ref(global_model)
        eps = float(getattr(self.args, 'anc_eps', 1e-12))
        if u_ref is None or float(torch.norm(u_ref).item()) <= eps:
            return self.fedavg(agent_updates_or_update_vec) if isinstance(agent_updates_or_update_vec, dict) else agent_updates_or_update_vec

        # Cache for downstream modules (e.g., EMA-Guard)
        self._anc_last_ref = u_ref.detach()

        # Dict of client updates
        if isinstance(agent_updates_or_update_vec, dict):
            aids = [aid for aid, u in agent_updates_or_update_vec.items() if u is not None]
            if len(aids) == 0:
                return torch.zeros(self.n_params, device=self.args.device)

            R = u_ref.detach().double().to(self.args.device)

            # Apply CONE (optionally bias-only)
            cone_scope = str(getattr(self.args, "anc_cone_scope", "bias")).lower()
            cap = float(getattr(self.args, 'anc_ortho_cap', 2.5))
            cap = max(0.0, cap)

            processed = {}
            anc_stats = []
            if cone_scope == "bias":
                b_start, b_end = self._get_flab_bias_range(global_model)
                b_start = max(0, int(b_start))
                b_end = min(int(self.n_params), int(b_end))
                for aid in aids:
                    u = agent_updates_or_update_vec[aid].detach().to(self.args.device)
                    u2 = u.detach().clone()
                    if b_end > b_start:
                        ub = u2[b_start:b_end]
                        rb = R[b_start:b_end]
                        diag = self._anc_projection_diagnostics(ub, rb, cap=cap)
                        if diag is not None:
                            anc_stats.append(diag)
                        u2b = self._anc_project(ub, rb, cap=cap)
                        u2[b_start:b_end] = u2b
                    processed[aid] = u2
                self._anc_print_stats(
                    anc_stats,
                    scope="bias",
                    cap=cap,
                    extra=f" bias_range=[{b_start},{b_end}) kept={len(aids)}"
                )
            else:
                for aid in aids:
                    u = agent_updates_or_update_vec[aid].detach().to(self.args.device)
                    diag = self._anc_projection_diagnostics(u, R, cap=cap)
                    if diag is not None:
                        anc_stats.append(diag)
                    processed[aid] = self._anc_project(u, R, cap=cap)
                self._anc_print_stats(anc_stats, scope="all", cap=cap, extra=f" kept={len(aids)}")

            # Cosine similarities (memory-safe)
            U = torch.stack([processed[aid].detach().double().to(self.args.device) for aid in aids], dim=0)
            r_norm = torch.norm(R) + eps
            u_norms = torch.norm(U, dim=1) + eps
            cos_sims = torch.mv(U, R) / (u_norms * r_norm)

            # Match the legacy ANC behavior when anc_gamma_max = 0:
            # cosine weighting degenerates to uniform client-level averaging,
            # not data-size-weighted FedAvg.
            return torch.stack([processed[aid].detach().to(self.args.device) for aid in aids], dim=0).mean(dim=0).float()# Single update vector fallback: apply CONE (full space)
        u = agent_updates_or_update_vec.detach().to(self.args.device)
        R = u_ref.detach().to(self.args.device)
        cap = float(getattr(self.args, 'anc_ortho_cap', 2.5))
        cap = max(0.0, cap)
        diag = self._anc_projection_diagnostics(u, R, cap=cap)
        if diag is not None:
            self._anc_print_stats([diag], scope="single", cap=cap)
        u_out = self._anc_project(u, R, cap=cap)
        return u_out.to(agent_updates_or_update_vec.dtype)

    def _get_flab_bias_range(self, global_model):
            """Locate the slice range (start, end) of the final classification layer bias.

            We assume the last layer bias has shape [num_classes] and appears LAST among parameters.
            This is true for the provided CNN_MNIST/CNN_FMNIST/VGG9 models.
            """
            if self._flab_bias_range is not None:
                return self._flab_bias_range

            offset = 0
            candidates = []
            for name, p in global_model.named_parameters():
                n = int(p.numel())
                start, end = offset, offset + n
                offset = end
                if name.endswith('bias') and n == int(self.args.num_classes):
                    candidates.append((start, end, name))

            if not candidates:
                # Fallback: assume the last num_classes elements correspond to output bias.
                end = int(self.n_params)
                start = max(0, end - int(self.args.num_classes))
                self._flab_bias_range = (start, end)
                return self._flab_bias_range

            start, end, _ = candidates[-1]
            self._flab_bias_range = (start, end)
            return self._flab_bias_range

    def _pcr_update(self, target_gamma):
        """Update PCR counters for one training round.

        PCR counts the fraction of rounds where the inferred target_gamma equals args.target_class.
        If target_gamma is None/invalid, the round is counted as a miss.
        """
        # Only meaningful for defenses that infer a target label.
        if str(getattr(self.args, 'defense', '')).upper() not in ('FLAB', 'FedDSG'):
            return
        self._pcr_total_rounds += 1
        try:
            true_t = int(getattr(self.args, 'target_class'))
        except Exception:
            true_t = None
        try:
            pred_t = None if target_gamma is None else int(target_gamma)
        except Exception:
            pred_t = None
        if (true_t is not None) and (pred_t is not None) and (pred_t == true_t):
            self._pcr_hit_rounds += 1

    def report_pcr(self):
        """Print PCR once after training finishes."""
        if str(getattr(self.args, 'defense', '')).upper() not in ('FLAB', 'FedDSG'):
            return
        total = int(getattr(self, '_pcr_total_rounds', 0))
        hit = int(getattr(self, '_pcr_hit_rounds', 0))
        if total <= 0:
            print('PCR=NA')
            return
        pcr = 100.0 * float(hit) / float(total)
        # Format matches user's requirement: only show PCR=...
        print(f"PCR={pcr:.2f}%")

    def aggregate_updates(self, global_model, agent_updates_dict, agent_cur_parameters_dict):

        lr_vector = torch.Tensor([self.server_lr] * self.n_params).to(self.args.device)
        if self.args.defense == 'FedAvg':
            aggregated_updates = self.fedavg(agent_updates_dict)

        elif self.args.defense =='Krum':
            aggregated_updates = self.krum( agent_updates_dict,3)

        elif self.args.defense =='Median':
            aggregated_updates = self.median(agent_updates_dict)

        elif self.args.defense =='RLR':
            lr_vector = self.rlr(agent_updates_dict, rlr_threshold=5)
            aggregated_updates = self.fedavg(agent_updates_dict)

        elif self.args.defense =='FoolsGold':
            aggregated_updates = self.foolsgold(agent_updates_dict)

        elif self.args.defense =='FLTrust':
            aggregated_updates = self.fltrust(global_model, agent_updates_dict, aux_samples=10)

        elif self.args.defense =='FLAME':
            aggregated_updates = self.flame(agent_updates_dict, agent_cur_parameters_dict)

        elif self.args.defense =='MultiMetrics':
            aggregated_updates = self.multi_metrics(global_model, agent_cur_parameters_dict, agent_updates_dict, p=0.3)
        elif self.args.defense == 'ANC':
            # ANC-only ablation: apply ANC on raw client updates (no FLAB filtering)
            aggregated_updates = self.anc(global_model, agent_updates_dict)

        elif self.args.defense =='FedDLAD':
            aggregated_updates = self.combined_aggregation(agent_updates_dict, agent_cur_parameters_dict)

        elif self.args.defense == 'FLAB':
            # FLAB (original paper): no per-client robust scaling (no IQR/MAD normalization),
            # vote by *counts* within the high-degree cluster, and remove ALL updates whose anomaly bias index equals the inferred target.
            kept_updates = self.flab_original(global_model, agent_updates_dict, return_kept=True)
            aggregated_updates = self.fedavg(kept_updates)
            # Ensure no stale ANC reference is reused downstream.
            self._anc_last_ref = None

        elif self.args.defense == 'FedDSG':
            # FedDSG = SBF-based screening (relative/energy/sharpness) + (optional) GDC + (optional) EMA-Guard.
            kept_updates, removed_updates = self.sacra_screen(
                global_model, agent_updates_dict, return_kept=True, return_removed=True
            )

            # Need the current-round anchor reference if we will run EMA-Guard.
            need_ref = self._anc_parse_bool(getattr(self.args, 'ema_guard', False), default=False)

            # 1) Aggregate trusted (kept) updates (optionally with ANC)
            if self._anc_parse_bool(getattr(self.args, 'anc', False), default=False):
                trusted_update = self.anc(global_model, kept_updates)  # also refreshes self._anc_last_ref
            else:
                trusted_update = self.fedavg(kept_updates)
                # Avoid reusing stale references when ANC is off.
                self._anc_last_ref = None
                if need_ref and (self.anchor_loader is not None):
                    ref_vec = self._anc_update_ref(global_model)
                    if ref_vec is not None:
                        self._anc_last_ref = ref_vec.detach()

            aggregated_updates = trusted_update

        cur_global_params = parameters_to_vector(global_model.parameters())
        new_global_params = (cur_global_params + lr_vector * aggregated_updates).float()

        # EMA-Guard (after FedDSG (+optional GDC)): maintain a shadow global trajectory updated ONLY by anchor reference,
        # then safety-merge the deployed global model towards it. This mitigates irreversible backdoor injection
        # when a few rounds are mis-filtered.
        if (self.args.defense == 'FedDSG') and self._anc_parse_bool(getattr(self.args, 'ema_guard', False), default=False):
            ref_vec = getattr(self, '_anc_last_ref', None)
            if ref_vec is not None:
                mu = float(getattr(self.args, 'ema_mu', 0.02))
                beta = float(getattr(self.args, 'ema_beta', 0.10))
                mu = min(max(mu, 0.0), 1.0)
                beta = min(max(beta, 0.0), 1.0)
                # EMA warm-up (optional): gradually enable EMA update/merge in early rounds.
                warmup_rounds = int(getattr(self.args, 'ema_warmup_rounds', 0))
                warmup_mode = str(getattr(self.args, 'ema_warmup_mode', 'linear')).lower()
                if warmup_rounds > 0:
                    if warmup_mode == 'hard':
                        warmup_factor = 0.0 if int(self.cur_round) < warmup_rounds else 1.0
                    else:
                        warmup_factor = min(1.0, float(int(self.cur_round) + 1) / float(warmup_rounds))
                else:
                    warmup_factor = 1.0
                mu_eff = mu * warmup_factor
                beta_eff = beta * warmup_factor
                if self._ema_params is None:
                    self._ema_params = cur_global_params.detach().float().clone()
                # Anchor-only trusted-track params (one-step from current params along anchor reference)
                anchor_params = (cur_global_params + lr_vector * ref_vec.to(lr_vector.dtype)).float()
                self._ema_params = ((1.0 - mu_eff) * self._ema_params + mu_eff * anchor_params).float()
                new_global_params = ((1.0 - beta_eff) * new_global_params + beta_eff * self._ema_params).float()
                if int(getattr(self.args, 'ema_debug', 0)) > 0:
                    try:
                        rn = float(torch.norm(ref_vec).item())
                        en = float(torch.norm(self._ema_params).item())
                        nn = float(torch.norm(new_global_params).item())
                        print(f"[EMA] mu={mu:.3f} beta={beta:.3f} ||ref||={rn:.3e} ||ema||={en:.3e} ||new||={nn:.3e}")
                    except Exception:
                        pass
        vector_to_parameters(new_global_params, global_model.parameters())
        return


# ========================================================================================================================


    # 1.FedAvg
    def fedavg(self, agent_updates_dict):
        sm_updates, total_data = 0, 0
        for agent_id, update in agent_updates_dict.items():
            n_agent_data = self.agent_data_sizes[agent_id]
            sm_updates += n_agent_data * update
            total_data += n_agent_data
        return sm_updates / total_data


# ========================================================================================================================


    # 2.Krum
    def krum(self, agent_updates_dict, f):
        agent_ids = list(agent_updates_dict.keys())
        updates = np.array([agent_updates_dict[agent_id].cpu().numpy() for agent_id in agent_ids])
        n_clients = len(updates)
        scores = []
        for i in range(n_clients):
            distances = []
            for j in range(n_clients):
                if i != j:
                    dist = euclidean(updates[i], updates[j])
                    distances.append(dist)
            distances.sort()
            trimmed_distances = distances[:n_clients - f - 2]
            score = sum(trimmed_distances)
            scores.append((score, i))
        scores.sort()
        best_client_index = scores[0][1]
        best_agent_id = agent_ids[best_client_index]
        aggregated_updates = agent_updates_dict[best_agent_id]
        return aggregated_updates


# ========================================================================================================================


    # 3. Median
    def median(self, agent_updates_dict):
        agent_ids = list(agent_updates_dict.keys())
        updates = np.array([agent_updates_dict[agent_id].cpu().numpy() for agent_id in agent_ids])
        updates = updates.transpose()
        median_update = np.median(updates, axis=1)
        median_update = torch.tensor(median_update).to(self.args.device)
        return median_update


# ========================================================================================================================


    # 4.RLR
    def rlr(self, agent_updates_dict, rlr_threshold):
        agent_updates_sign = [torch.sign(update) for update in agent_updates_dict.values()]
        sm_of_signs = torch.abs(sum(agent_updates_sign))
        sm_of_signs[sm_of_signs < rlr_threshold] = -self.server_lr
        sm_of_signs[sm_of_signs >= rlr_threshold] = self.server_lr
        return sm_of_signs.to(self.args.device)


# ========================================================================================================================


    # 5.FoolsGold
    def foolsgold(self, agent_updates_dict):
        total_update = 0
        agent_ids = list(agent_updates_dict.keys())
        for agent_id in agent_ids:
            update = agent_updates_dict[agent_id].cpu().numpy()
            if agent_id not in self.history_updates:
                self.history_updates[agent_id] = update
            else:
                self.history_updates[agent_id] += update

        updates = np.array([self.history_updates[agent_id] for agent_id in agent_ids])
        n_clients = len(updates)
        cs = smp.cosine_similarity(updates) - np.eye(n_clients)
        maxcs = np.max(cs, axis=1)

    # FedDLAD secondary-filtering (secondary filtering): keep this for the FedDLAD defense
        for i in range(n_clients):
            for j in range(n_clients):
                if i == j:
                    continue
                if maxcs[i] < maxcs[j]:
                    cs[i][j] = cs[i][j] * maxcs[i] / maxcs[j]

        wv = 1 - (np.max(cs, axis=1))
        wv[wv > 1] = 1
        wv[wv < 0] = 0

        wv = wv / np.max(wv)
        wv[(wv == 1)] = 0.99

        wv = (np.log(wv / (1 - wv)) + 0.5)
        wv[(np.isinf(wv) + wv > 1)] = 1
        wv[(wv < 0)] = 0

        for i in range (len(agent_ids)):
            total_update += wv[i] * agent_updates_dict[agent_ids[i]]
        return total_update / len(agent_ids)


# ========================================================================================================================


    #6. FLTrust
    def fltrust(self, global_model, agent_updates_dict, aux_samples):

        criterion = nn.CrossEntropyLoss().to(self.args.device)
        aux_idxs = []
        train_dataset, _ = utils.get_datasets(self.args.data) 
        for i in range(self.args.num_classes):
            idxs = (train_dataset.targets == i).nonzero().flatten().tolist() 
            random_idxs = random.sample(idxs, min(len(idxs), aux_samples))
            aux_idxs.extend(random_idxs)
        aux_train_set = Subset(copy.deepcopy(train_dataset), aux_idxs) 
        aux_loader = DataLoader(aux_train_set, batch_size=len(aux_train_set), shuffle=False,
                                pin_memory=False)

        reference_update = self.server_train(global_model, criterion, aux_loader)
        reference_update_norm = torch.norm(reference_update)

        total_score = 0
        total_update = 0

        for agent_id, update in agent_updates_dict.items():
            agent_update_norm = torch.norm(agent_updates_dict[agent_id])

            if agent_update_norm != 0:
                scale_factor = reference_update_norm / agent_update_norm
                update = agent_updates_dict[agent_id] * scale_factor
                sim_cosine = torch.nn.functional.cosine_similarity(reference_update.unsqueeze(0), update.unsqueeze(0))
                trust_score = self.relu(sim_cosine.detach().cpu().numpy())
                score_tensor = trust_score.clone().detach().to(self.args.device)
                total_score += score_tensor
                weighted_update = score_tensor * update
                total_update += weighted_update

        return total_update / total_score


# ========================================================================================================================


    #7. FLAME
    def flame(self, agent_updates_dict, agent_cur_parameters_dict):
        total_update = 0
        update_vectors = {agent_id: update.detach().cpu().numpy().astype(np.float64)
                           for agent_id, update in agent_updates_dict.items()}

        l2_norms = [np.linalg.norm(update, ord=2) for update in update_vectors.values()]
        median_norm = np.median(l2_norms)

        parameter_vectors = {agent_id: update.detach().cpu().numpy().astype(np.float64)
                           for agent_id, update in agent_cur_parameters_dict.items()}

        parameter_matrix = np.array(list(parameter_vectors.values()))
        cosine_matrix_distance = 1 - cosine_similarity(parameter_matrix)

        hdbscan = HDBSCAN(min_cluster_size=len(cosine_matrix_distance) // 2 + 1, min_samples=1,
                          allow_single_cluster=True, metric='precomputed')
        cluster_labels = hdbscan.fit_predict(cosine_matrix_distance)

        clustered_agents = {}
        for i, label in enumerate(cluster_labels):
            agent_id = list(parameter_vectors.keys())[i]
            if label not in clustered_agents:
                clustered_agents[label] = []
            clustered_agents[label].append(agent_id)
        cluster_0 = clustered_agents.get(0, [])

        for agent_id in cluster_0:
            update_vector = update_vectors[agent_id]
            update_norm = np.linalg.norm(update_vector, ord=2)
            if update_norm > median_norm:
                scale_factor = median_norm / update_norm
                update_vector = update_vector * scale_factor
            total_update += update_vector
        print(f'ids:{cluster_0}')
        total_update = torch.tensor(total_update, dtype=torch.float32).to(self.args.device)
        total_update /= len(cluster_0)
        noise_shape = next(iter(agent_updates_dict.values())).size()
        noise = torch.normal(mean=0, std=0.001 * median_norm, size=noise_shape).to(self.args.device)
        return total_update + noise


# ========================================================================================================================


    #8. MultiMetrics
    def multi_metrics(self, global_model, agent_cur_parameters_dict, agent_updates_dict, p):
            cos_dis = []
            manhattan_dis = []
            euclidean_dis = []

            # Get global model parameters and flatten them
            global_model_params = []
            for param in global_model.parameters():
                global_model_params.append(param.detach().cpu().numpy().flatten())
            global_model_flat = np.concatenate(global_model_params)

            # For each agent's current model parameters (assumed already flattened)
            for agent_id, agent_model in agent_cur_parameters_dict.items():
                # Since agent_model is already a Tensor, no need to call parameters()
                agent_model_flat = agent_model.detach().cpu().numpy().flatten()

                # Compute Cosine distance
                cosine_distance = float(
                    (1 - np.dot(global_model_flat, agent_model_flat) / (
                            np.linalg.norm(global_model_flat) * np.linalg.norm(agent_model_flat))) ** 2
                )

                manhattan_distance = float(np.linalg.norm(global_model_flat - agent_model_flat, ord=1))
                euclidean_distance = np.linalg.norm(global_model_flat - agent_model_flat)
                cos_dis.append(cosine_distance)
                manhattan_dis.append(manhattan_distance)
                euclidean_dis.append(euclidean_distance)

            # Now we need to compute the absolute differences for each agent
            total_diff_cos = np.zeros(len(agent_cur_parameters_dict))  # For cosine distances
            total_diff_manhattan = np.zeros(len(agent_cur_parameters_dict))  # For Manhattan distances
            total_diff_euclidean = np.zeros(len(agent_cur_parameters_dict))  # For Euclidean distances

            # Calculate the absolute differences for each agent against others for each metric separately
            for i in range(len(agent_cur_parameters_dict)):
                for j in range(len(agent_cur_parameters_dict)):
                    if i != j:
                        # Calculate the absolute difference for each metric separately
                        diff_cos = np.abs(cos_dis[i] - cos_dis[j])
                        diff_manhattan = np.abs(manhattan_dis[i] - manhattan_dis[j])
                        diff_euclidean = np.abs(euclidean_dis[i] - euclidean_dis[j])

                        # Add the absolute differences to the total for each metric
                        total_diff_cos[i] += diff_cos
                        total_diff_manhattan[i] += diff_manhattan
                        total_diff_euclidean[i] += diff_euclidean

            # Combine the differences into a tri_distance matrix
            tri_distance = np.vstack([total_diff_cos, total_diff_manhattan, total_diff_euclidean]).T

            # Calculate the covariance matrix of the tri_distance
            cov_matrix = np.cov(tri_distance.T)
            # Compute the inverse of the covariance matrix
            inv_matrix = np.linalg.inv(cov_matrix)

            # Calculate the Mahalanobis distance for each agent
            ma_distances = []
            for i in range(len(agent_cur_parameters_dict)):
                t = tri_distance[i]
                ma_dis = np.dot(np.dot(t, inv_matrix), t.T)  # Mahalanobis distance
                ma_distances.append(ma_dis)

            # Now, we can use the Mahalanobis distances (ma_distances) to rank the agents
            scores = ma_distances
            # Sort agents by their Mahalanobis distance (lower score is better)
            sorted_agent_indices = np.argsort(scores)

            # Calculate the number of agents to select based on the proportion p
            num_agents_to_select = int(len(sorted_agent_indices) * p)
            # Select the agents with the lowest Mahalanobis distances based on the proportion p
            selected_agent_ids = [list(agent_cur_parameters_dict.keys())[i] for i in
                                  sorted_agent_indices[:num_agents_to_select]]

            print(f"selected agents ids: {selected_agent_ids}")
            # Aggregating updates based on selected agents
            sm_updates, total_data = 0, 0
            for agent_id, update in agent_updates_dict.items():
                if agent_id in selected_agent_ids:
                    n_agent_data = self.agent_data_sizes[
                        agent_id]  # Assuming self.agent_data_sizes is defined somewhere
                    sm_updates += n_agent_data * update
                    total_data += n_agent_data

            # Return the aggregated model update normalized by total data size
            return sm_updates / total_data


# ========================================================================================================================


    #9. 
    def aggregate(self, selected_ids, agent_updates_dict):
        sm_updates, total_data = 0, 0
        agent_ids = []
        all_agent_ids = list(agent_updates_dict.keys())
        for idx in selected_ids:
            agent_id = all_agent_ids[idx]
            agent_ids.append(agent_id)

        for agent_id, update in agent_updates_dict.items():
            if agent_id in agent_ids:
                n_agent_data = self.agent_data_sizes[agent_id]
                sm_updates += n_agent_data * update
                total_data += n_agent_data

        print(f'ids:{agent_ids}')
        return sm_updates / total_data

    def cluster(self, init_ids, data):
            clusterer = KMeans(n_clusters=len(init_ids), init=[data[i] for i in init_ids], n_init=1)
            cluster_labels = clusterer.fit_predict(data)
            return cluster_labels

    kl_loss = lambda mu, logvar: -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    recon_loss = torch.nn.MSELoss(reduction='sum')

    def _flatten_model(self, model_update, layer_list=None, ignore=None):
        k_list = []
        for k in model_update.keys():
            if ignore is not None and ignore in k:
                continue
            for target_k in layer_list:
                if target_k in k:
                    k_list.append(k)
                    break
        return torch.concat([model_update[k].flatten() for k in k_list])

    def build_dif_set(self, data):
            dif_set = []
            for i in range(len(data)):
                for j in range(len(data)):
                    if i != j:
                        dif_set.append(data[i] - data[j])
            return dif_set

    def obtain_dif(self, base, target):
            dif_set = []
            for item in base:
                if torch.sum(item - target) != 0.0:
                    dif_set.append(item - target)
                    dif_set.append(target - item)
            return dif_set

    def _init_weights(self, model, init_type):
            if init_type not in ['none', 'xavier', 'kaiming']:
                raise ValueError('init must in "none", "xavier" or "kaiming"')

            def init_func(m):
                classname = m.__class__.__name__
                if hasattr(m, 'weight') and (classname.find('Conv') != -1 or classname.find('Linear') != -1):
                    if init_type == 'xavier':
                        xavier_normal_(m.weight.data, gain=1.0)
                    elif init_type == 'kaiming':
                        kaiming_normal_(m.weight.data, nonlinearity='relu')

            if init_type != 'none':
                model.apply(init_func)

    def train_vae(self, vae, data, num_epoch, latent, hidden):

            data = torch.stack(data, dim=0)
            data = torch.sigmoid(data)
            if vae is None:
                vae = VAE(input_dim=len(data[0]), latent_dim=latent, hidden_dim=hidden).to(self.args.device)
                self._init_weights(vae, 'kaiming')
            vae = vae.to(self.args.device)
            vae.train()
            train_loader = DataLoader(MyDST(data), batch_size=8, shuffle=True)
            optimizer = torch.optim.Adam(vae.parameters())
            for epoch in range(num_epoch):
                for _, x in enumerate(train_loader):
                    optimizer.zero_grad()
                    x = x.to(self.args.device)
                    recon_x, mu, logvar = vae(x)
                    recon = recon_loss(recon_x, x)
                    kl = kl_loss(mu, logvar)
                    kl = torch.mean(kl)
                    loss = recon + kl
                    loss.backward()
                    optimizer.step()

            vae = vae.cpu()
            return vae



    def COF(self, agent_cur_parameters_dict):
        parameter_vectors = {agent_id: update.detach().cpu().numpy().astype(np.float64)
                             for agent_id, update in agent_cur_parameters_dict.items()}
        parameter_matrix = np.array(list(parameter_vectors.values()))

        cosine_distance = 1 - cosine_similarity(parameter_matrix)
        cof = COF(contamination=0.1, n_neighbors=24)
        cof.fit(cosine_distance)
        connectivity_distances = cof.decision_function(cosine_distance)

        agent_anomaly_scores = {agent_id: connectivity_distances[idx] for idx, agent_id in
                                enumerate(parameter_vectors.keys())}

        k1 = self.args.bg
        sorted_id = sorted(agent_anomaly_scores.items(), key=lambda x: x[1])
        benign_id = sorted_id[:k1]
        benign_id_list = [item[0] for item in benign_id]
        return benign_id_list

    def combined_aggregation(self, agent_updates_dict, agent_cur_parameters_dict):
        norms = []
        reference_ids = self.COF(agent_cur_parameters_dict)

        for agent_id, update in agent_updates_dict.items():
            if agent_id in reference_ids:
                norm = np.linalg.norm(update.detach().cpu().numpy())
                norms.append(norm)
        median_norm = np.median(norms)

        for agent_id, update in agent_updates_dict.items():
            update_norm = np.linalg.norm(update.detach().cpu().numpy())
            if update_norm > median_norm:
                scale_factor = median_norm / update_norm
                update *= scale_factor
                agent_updates_dict[agent_id] = update

        all_updates = []
        total_outlier_count = 0
        for agent_id, update in agent_updates_dict.items():
            update_vector = update.clone()
            all_updates.append(update_vector.cpu().numpy())
        all_updates = np.array(all_updates)
        q1 = np.percentile(all_updates, 25, axis=0)
        q3 = np.percentile(all_updates, 75, axis=0)
        iqr = q3 - q1
        lower_bound = q1 - self.args.iqr_scale * iqr  # 0.6
        upper_bound = q3 + self.args.iqr_scale * iqr

        dimension_outlier_count = 0
        for agent_id, update in agent_updates_dict.items():
            update_vector = update.clone().cpu().numpy()
            mask = (update_vector < lower_bound) | (update_vector > upper_bound)
            total_outlier_count += np.sum(mask)
            update_vector[mask] = -update_vector[mask]
            dimension_outlier_count += mask
            agent_updates_dict[agent_id] = torch.from_numpy(update_vector).float().to(self.args.device)

        noise_mask = (dimension_outlier_count > 0).astype(int)
        count = noise_mask.sum().item()

        reference_update, reference_data = 0, 0
        for agent_id, update in agent_updates_dict.items():
            if agent_id in reference_ids:
                reference_data += self.agent_data_sizes[agent_id]
                reference_update += self.agent_data_sizes[agent_id] * agent_updates_dict[agent_id]
        reference_update /= reference_data

        pardoned_ids, score_dict = self.secondary_filtering(reference_ids, reference_update, agent_updates_dict,
                                                            k2=self.args.pg)
        pardoned_update, score = 0, 0

        if pardoned_ids:
            for agent_id in pardoned_ids:
                pardoned_update += score_dict[agent_id] * agent_updates_dict[agent_id]
                score += score_dict[agent_id]
            pardoned_update /= score
            total_update = len(reference_ids) / len(reference_ids + pardoned_ids) * reference_update + len(
                pardoned_ids) / len(reference_ids + pardoned_ids) * pardoned_update
        else:
            total_update = reference_update
        self.print(reference_ids, pardoned_ids)
        return total_update

    def secondary_filtering(self, ref_ids, reference_update, agent_updates_dict, k2):
        score_dict = {}
        for agent_id, update in agent_updates_dict.items():
            if agent_id not in ref_ids:
                sim_cosine = \
                cosine_similarity(reference_update.cpu().numpy().reshape(1, -1), update.cpu().numpy().reshape(1, -1))[
                    0][0]
                score = self.relu(sim_cosine)
                score_dict[agent_id] = score

        filtered_score_dict = {agent_id: score for agent_id, score in score_dict.items() if score != 0}
        sorted_ids = sorted(filtered_score_dict, key=filtered_score_dict.get, reverse=True)[:k2]
        return sorted_ids, score_dict

    def print(self, reference_ids, pardoned_ids):
        print(f'PardonedID---{pardoned_ids}')
        print(f'TrustedID---{reference_ids}')
        print(f'IDs---{reference_ids + pardoned_ids}')

    # -------------------------------------------------
    #11. FLAB (original, paper baseline)
    # -------------------------------------------------
    def flab_original(self, global_model, agent_updates_dict, return_kept=False, return_removed=False):
        """Original FLAB (paper): raw degree = |min(b) - median(b\{min})|, KMeans(2) on degrees,
        vote by *counts* in the high-degree cluster, then remove ALL updates whose anomaly bias index
        equals the inferred target label."""
        self._flab_round += 1
        dbg = int(getattr(self.args, "flab_debug", 0))

        agent_ids = list(agent_updates_dict.keys())
        n_clients = len(agent_ids)
        if n_clients <= 1:
            kept_updates = agent_updates_dict
            removed_updates = {}
            if return_kept and return_removed:
                return kept_updates, removed_updates
            if return_kept:
                return kept_updates
            if return_removed:
                return removed_updates
            return self.fedavg(kept_updates)

        b_start, b_end = self._get_flab_bias_range(global_model)
        M = int(b_end - b_start)
        if M <= 1:
            kept_updates = agent_updates_dict
            removed_updates = {}
            if return_kept and return_removed:
                return kept_updates, removed_updates
            if return_kept:
                return kept_updates
            if return_removed:
                return removed_updates
            return self.fedavg(kept_updates)

        sign = -1.0  # anomaly bias uses -Δb as described in the paper
        degrees = []
        gammas = []

        # normalize by estimated local SGD steps so degrees are comparable across clients
        bs = max(1, int(getattr(self.args, "bs", 1)))
        local_ep = max(1, int(getattr(self.args, "local_ep", 1)))

        for aid in agent_ids:
            u = agent_updates_dict[aid]
            b_delta = u[b_start:b_end].detach().cpu().double().numpy()

            ds = 0
            try:
                ds = int(self.agent_data_sizes.get(aid, 0))
            except Exception:
                ds = 0
            steps = max(1, local_ep * math.ceil(ds / bs)) if ds > 0 else local_ep
            b_delta = b_delta / float(steps)

            b = (sign * b_delta).reshape(-1)  # shape (M,)
            gamma = int(np.argmin(b))
            min_val = float(b[gamma])

            if M == 2:
                med_wo = float(b[1 - gamma])
            else:
                med_wo = float(np.median(np.delete(b, gamma)))

            deg = float(abs(min_val - med_wo))
            degrees.append(deg)
            gammas.append(gamma)

        degrees = np.asarray(degrees, dtype=np.float64)
        gammas = np.asarray(gammas, dtype=np.int64)

        # If there is effectively no separation, do nothing.
        if float(np.std(degrees)) <= 1e-12:
            kept_updates = agent_updates_dict
            removed_updates = {}
            if return_kept and return_removed:
                return kept_updates, removed_updates
            if return_kept:
                return kept_updates
            if return_removed:
                return removed_updates
            return self.fedavg(kept_updates)

        # 2-means clustering on degrees (paper).
        km = KMeans(n_clusters=2, random_state=0, n_init=10)
        labels = km.fit_predict(degrees.reshape(-1, 1))
        mean0 = float(degrees[labels == 0].mean()) if np.any(labels == 0) else -np.inf
        mean1 = float(degrees[labels == 1].mean()) if np.any(labels == 1) else -np.inf
        suspicious_label = 0 if mean0 > mean1 else 1
        active = [i for i in range(n_clients) if labels[i] == suspicious_label]

        if len(active) == 0:
            kept_updates = agent_updates_dict
            removed_updates = {}
            if return_kept and return_removed:
                return kept_updates, removed_updates
            if return_kept:
                return kept_updates
            if return_removed:
                return removed_updates
            return self.fedavg(kept_updates)

        target_gamma = None
        while True:
            V = np.zeros(M, dtype=np.float64)
            for idx in active:
                V[int(gammas[idx])] += 1.0  # count (paper)

            vmax = float(V.max()) if V.size > 0 else 0.0
            top = np.where(np.isclose(V, vmax))[0].tolist()
            if len(top) == 1:
                target_gamma = int(top[0])
                break

            # tie: drop the smallest-degree element in the suspicious cluster and repeat (paper)
            if len(active) <= 1:
                target_gamma = int(top[0])
                break
            drop = min(active, key=lambda k: degrees[k])
            active.remove(drop)
            if len(active) == 0:
                target_gamma = None
                break

        self._flab_last_target_gamma = target_gamma

        # PCR counter (one round)
        self._pcr_update(target_gamma)

        if target_gamma is None:
            kept_updates = agent_updates_dict
            removed_updates = {}
        else:
            kept_updates = {}
            removed_updates = {}
            for aid, u in agent_updates_dict.items():
                # remove ALL updates whose anomaly bias index equals inferred target label
                b_delta = u[b_start:b_end].detach().cpu().double().numpy()
                ds = 0
                try:
                    ds = int(self.agent_data_sizes.get(aid, 0))
                except Exception:
                    ds = 0
                steps = max(1, local_ep * math.ceil(ds / bs)) if ds > 0 else local_ep
                b_delta = b_delta / float(steps)
                b = (sign * b_delta).reshape(-1)
                gamma = int(np.argmin(b))
                if gamma == int(target_gamma):
                    removed_updates[aid] = u
                else:
                    kept_updates[aid] = u

        if dbg >= 1:
            kept_n = len(kept_updates)
            rem_n = len(removed_updates)
            print(f"[FLAB] round={self._flab_round} M={M} target_gamma={target_gamma} kept={kept_n} removed={rem_n}")

        if return_kept and return_removed:
            return kept_updates, removed_updates
        if return_kept:
            return kept_updates
        if return_removed:
            return removed_updates
        return self.fedavg(kept_updates)

    # -------------------------------------------------
    #12. FedDSG (Semantic Bias Filter (SBF) + optional Geometric Direction Constraint (GDC) + optional EMA-Guard)
    # -------------------------------------------------
    def sacra_screen(self, global_model, agent_updates_dict, return_kept=False, return_removed=False):
        """Server-side FedDSG screening (Semantic Bias Filter (SBF) + Geometric Direction Constraint (GDC))."""
        self._flab_round += 1
        dbg = int(getattr(self.args, "flab_debug", 0))

        agent_ids = list(agent_updates_dict.keys())
        n_clients = len(agent_ids)
        if n_clients <= 1:
            kept_updates = agent_updates_dict
            removed_updates = {}
            if return_kept and return_removed:
                return kept_updates, removed_updates
            if return_kept:
                return kept_updates
            if return_removed:
                return removed_updates
            return self.fedavg(kept_updates)

        b_start, b_end = self._get_flab_bias_range(global_model)
        M = int(b_end - b_start)
        if M <= 1:
            kept_updates = agent_updates_dict
            removed_updates = {}
            if return_kept and return_removed:
                return kept_updates, removed_updates
            if return_kept:
                return kept_updates
            if return_removed:
                return removed_updates
            return self.fedavg(kept_updates)

        # -----------------------
        # Key fix for Non-IID:
        # degree := |min - median| / (robust_scale + eps)
        # robust_scale is computed per-client on the M-dim bias vector (IQR or MAD).
        # This turns "absolute amplitude anomaly" into "relative structural anomaly".
        # -----------------------
        def _robust_scale_iqr(x, eps=1e-12):
            # x: shape (M,)
            q1 = np.percentile(x, 25)
            q3 = np.percentile(x, 75)
            s = float(q3 - q1)
            return s if s > eps else eps

        def _robust_scale_mad(x, eps=1e-12):
            med = float(np.median(x))
            mad = float(np.median(np.abs(x - med)))
            return mad if mad > eps else eps

        def _compute_degrees_gammas(sign=-1.0):
            """
            sign=-1 means b = -delta_bias (gradient proxy, paper-aligned in this codebase).
            We keep your step-normalization (important), and add per-client robust normalization.
            """
            degrees = []
            gammas = []

            # choose scale mode: default IQR, you can switch to MAD by args.flab_scale="mad"
            scale_mode = str(getattr(self.args, "flab_scale", "iqr")).lower()
            eps = float(getattr(self.args, "flab_eps", 1e-12))

            for aid in agent_ids:
                u = agent_updates_dict[aid]
                b_delta = u[b_start:b_end].detach().cpu().double().numpy()

                # normalize by estimated local SGD steps so degrees are comparable across clients
                ds = 0
                try:
                    ds = int(self.agent_data_sizes.get(aid, 0))
                except Exception:
                    ds = 0
                bs = max(1, int(getattr(self.args, "bs", 1)))
                local_ep = max(1, int(getattr(self.args, "local_ep", 1)))
                steps = max(1, local_ep * math.ceil(ds / bs)) if ds > 0 else local_ep
                b_delta = b_delta / float(steps)

                b = (sign * b_delta).reshape(-1)  # shape (M,)

                gamma = int(np.argmin(b))
                min_val = float(b[gamma])

                if M > 1:
                    b_wo_min = np.delete(b, gamma)
                    med_wo = float(np.median(b_wo_min))
                else:
                    med_wo = float(np.median(b))

                # anomaly score (higher => more anomalous)
                # - 'relative': legacy, abs deviation normalized by robust scale
                # - 'energy'  : energy-concentration score at gamma (scale-invariant), strength-weighted
                # - 'sharpness': Scheme-A spikiness score gap*hhi_norm (bounded in [0,1], scale-invariant)
                score_mode = str(getattr(self.args, "flab_score_mode", "energy")).lower()

                if score_mode in ("relative", "ratio"):
                    d_abs = abs(min_val - med_wo)

                    # per-client robust scale
                    if scale_mode == "mad":
                        s = _robust_scale_mad(b, eps=eps)
                    else:
                        s = _robust_scale_iqr(b, eps=eps)

                    score = d_abs / s
                elif score_mode in ("sharpness", "spike"):
                    # Sharpness (Scheme A; single-client; scale-invariant; naturally bounded in [0,1]):
                    #   a = |Δb|, s = sum(a)
                    #   p_i = a_i / s (if s>0 else all-zeros)
                    #   gap = p(1) - p(2) ∈ [0, 1]
                    #   hhi = Σ p_i^2 ∈ [1/C, 1]
                    #   hhi_norm = (hhi - 1/C) / (1 - 1/C) ∈ [0, 1]
                    #   score = gap * hhi_norm
                    a = np.abs(b_delta).reshape(-1)  # use step-normalized magnitude (sign-invariant)
                    s_sum = float(np.sum(a))
                    if (not np.isfinite(s_sum)) or s_sum <= 0.0:
                        score = 0.0
                    else:
                        p = a / s_sum
                        if p.size >= 2:
                            top2 = np.partition(p, -2)[-2:]
                            p2 = float(min(top2[0], top2[1]))
                            p1 = float(max(top2[0], top2[1]))
                        elif p.size == 1:
                            p1 = float(p[0])
                            p2 = 0.0
                        else:
                            p1 = 0.0
                            p2 = 0.0
                        gap = p1 - p2
                        C = int(p.size)
                        if C <= 1:
                            hhi_norm = 0.0
                        else:
                            hhi = float(np.sum(p * p))
                            hhi_norm = (hhi - 1.0 / float(C)) / (1.0 - 1.0 / float(C))
                            # numerical guard for rare floating errors
                            if hhi_norm < 0.0:
                                hhi_norm = 0.0
                            elif hhi_norm > 1.0:
                                hhi_norm = 1.0
                        # clamp gap to [0,1] and form final score
                        if gap < 0.0:
                            gap = 0.0
                        elif gap > 1.0:
                            gap = 1.0
                        score = float(gap) * float(hhi_norm)
                else:
                    # Energy concentration at the gamma index (scale-invariant):
                    #   conc = dev[gamma]^2 / sum_j dev[j]^2
                    # Strength-weighted via log ratio vs mean energy of other dims.
                    dev = b - med_wo
                    E = dev * dev
                    E_total = float(np.sum(E)) + eps
                    E_gamma = float(E[gamma])

                    conc = E_gamma / E_total
                    if M > 1:
                        E_others = (E_total - E_gamma) / float(M - 1)
                    else:
                        E_others = E_total

                    strength = E_gamma / (E_others + eps)
                    score = conc * math.log1p(strength)

                    cap = float(getattr(self.args, "flab_score_cap", 0.0))
                    if cap > 0.0:
                        score = float(min(score, cap))

                degrees.append(float(score))
                gammas.append(gamma)

            return degrees, gammas

        def _run_pipeline(degrees):
            """FedDSG screening: split clients by anomaly score only.

            In FedDSG, KMeans(2) on anomaly degrees is used to identify a suspicious cluster C^γ.
            We then infer the global target label (target_gamma) by a WEIGHTED vote over anomaly-bias indices
            within C^γ (no iterative tie-breaking), and remove updates whose γ matches target_gamma.

            Returns:
              (removed_ids, kept_ids, labels, mean0, mean1, high_label)
            """
            deg_arr = np.array(degrees, dtype=np.float64).reshape(-1, 1)

            try:
                km = KMeans(n_clusters=2, n_init=10, random_state=0)
                labels = km.fit_predict(deg_arr)
            except Exception:
                return None

            mean0 = float(deg_arr[labels == 0].mean()) if np.any(labels == 0) else -float('inf')
            mean1 = float(deg_arr[labels == 1].mean()) if np.any(labels == 1) else -float('inf')
            high_label = 0 if mean0 >= mean1 else 1
            low_label = 1 - high_label

            removed_ids = [agent_ids[i] for i in range(n_clients) if labels[i] == high_label]
            kept_ids = [agent_ids[i] for i in range(n_clients) if labels[i] == low_label]

            # Degenerate cases: if clustering collapses, do not filter.
            if len(kept_ids) == 0 or len(kept_ids) == n_clients:
                return None

            return (removed_ids, kept_ids, labels, mean0, mean1, high_label)

        # Main (paper-aligned): b = -delta_bias
        degrees, gammas = _compute_degrees_gammas(sign=-1.0)
        res = _run_pipeline(degrees)
        if res is None:
            kept_updates = agent_updates_dict
            removed_updates = {}
            if return_kept and return_removed:
                return kept_updates, removed_updates
            if return_kept:
                return kept_updates
            if return_removed:
                return removed_updates
            return self.fedavg(kept_updates)

        removed_ids, kept_ids, labels, mean0, mean1, high_label = res

        # -----------------------
        # FedDSG target inference (weighted vote; NO iteration)
        #
        # 1) Use KMeans high-degree cluster as the suspicious set C^γ
        # 2) Infer target_gamma by WEIGHTED voting over anomaly-bias indices γ_i:
        #        V[m] = Σ_{i in C^γ, γ_i=m} w_i,   w_i = max(degree_i, eps)
        #    Under continuous scores (energy/sharpness), ties are exceedingly rare, so we do NOT iterate.
        # 3) Remove clients whose γ_i equals target_gamma.
        #    Scope is controlled by args.sacra_remove_scope:
        #      - "all"        : remove γ==target across ALL clients (FLAB-aligned; default)
        #      - "suspicious" : remove γ==target only within the suspicious cluster
        # -----------------------
        deg_all = np.asarray(degrees, dtype=np.float64)
        gam_all = np.asarray(gammas, dtype=np.int64)

        suspicious_idx = [i for i in range(n_clients) if labels[i] == int(high_label)]
        target_gamma = None
        if len(suspicious_idx) > 0:
            eps_vote = float(getattr(self.args, "sacra_vote_eps", 1e-12))
            V = np.zeros(M, dtype=np.float64)
            for i in suspicious_idx:
                w = float(deg_all[i])
                if not np.isfinite(w):
                    continue
                if w < eps_vote:
                    w = eps_vote
                V[int(gam_all[i])] += w

            vmax = float(V.max()) if V.size > 0 else 0.0
            top = np.where(np.isclose(V, vmax))[0].tolist() if V.size > 0 else []
            if len(top) == 1:
                target_gamma = int(top[0])
            elif len(top) > 1:
                # Extremely rare under continuous weights; break ties by counts, then smallest index.
                cnt = np.zeros(M, dtype=np.int64)
                for i in suspicious_idx:
                    cnt[int(gam_all[i])] += 1
                cmax = int(cnt[top].max()) if len(top) > 0 else 0
                top2 = [int(t) for t in top if int(cnt[t]) == cmax]
                target_gamma = int(min(top2)) if len(top2) > 0 else int(min(top))

        # cache for logging / downstream analysis
        self._flab_last_target_gamma = target_gamma

        # PCR counter (one round)
        self._pcr_update(target_gamma)

        remove_scope = str(getattr(self.args, "sacra_remove_scope", "all")).lower()
        removed_ids = []
        kept_ids = []
        if target_gamma is None:
            kept_ids = agent_ids[:]  # do nothing
        else:
            for i, aid in enumerate(agent_ids):
                g_i = int(gam_all[i])
                in_susp = (labels[i] == int(high_label))
                do_remove = (g_i == int(target_gamma)) and (in_susp if remove_scope == "suspicious" else True)
                if do_remove:
                    removed_ids.append(aid)
                else:
                    kept_ids.append(aid)

        kept_updates = {aid: agent_updates_dict[aid] for aid in kept_ids}
        removed_updates = {aid: agent_updates_dict[aid] for aid in removed_ids}

        # Safety: if we removed everything, fall back to no filtering.
        if len(kept_updates) == 0:
            kept_updates = agent_updates_dict
            removed_updates = {}
            removed_ids = []
            kept_ids = agent_ids[:]
        if dbg >= 1:
            deg_all = np.array(degrees, dtype=np.float64)
            low_label = 1 - int(high_label)
            deg_low = deg_all[labels == low_label] if np.any(labels == low_label) else deg_all
            deg_high = deg_all[labels == int(high_label)] if np.any(labels == int(high_label)) else deg_all

            print(
                f"[FedDSG][DBG] r={self._flab_round} n={n_clients} M={M} bias_range=[{b_start},{b_end}) "
                f"deg_all(min/med/max)={deg_all.min():.3e}/{np.median(deg_all):.3e}/{deg_all.max():.3e} "
                f"deg_low(min/med/max)={deg_low.min():.3e}/{np.median(deg_low):.3e}/{deg_low.max():.3e} "
                f"deg_high(min/med/max)={deg_high.min():.3e}/{np.median(deg_high):.3e}/{deg_high.max():.3e} "
                f"kmeans_mean0={mean0:.3e} mean1={mean1:.3e} removed={len(removed_ids)}/{n_clients}"
            )

        if dbg >= 2:

            degrees_p, gammas_p = _compute_degrees_gammas(sign=+1.0)
            res_p = _run_pipeline(degrees_p)
            if res_p is None:
                print(f"[FLABDBG] r={self._flab_round} sign=+delta_bias pipeline_failed")
            else:
                removed_ids_p, kept_ids_p, labels_p, m0p, m1p, high_label_p = res_p
                print(
                    f"[FedDSG][DBG] r={self._flab_round} sign=+delta_bias removed={len(removed_ids_p)}/{n_clients} "
                    f"kmeans_mean0={m0p:.3e} mean1={m1p:.3e}"
                )
        if dbg >= 1:
            print(f"[FedDSG] target_gamma={target_gamma} suspicious={len(suspicious_idx)}/{n_clients} removed={len(removed_ids)}/{n_clients} scope={remove_scope} ids={removed_ids}")
        if return_kept and return_removed:
            return kept_updates, removed_updates
        if return_kept:
            return kept_updates
        if return_removed:
            return removed_updates
        return self.fedavg(kept_updates)
