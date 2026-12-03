import torch
import argparse

def args_parser():
    parser = argparse.ArgumentParser()

    parser.add_argument('--data', type=str, default='svhn',
                        help="the dataset to be trained on")

    parser.add_argument('--num_agents', type=int, default=100,
                        help="number of agents")

    parser.add_argument('--backdoor_frac', type=float, default=0.4,
                        help="fraction of backdoor agents")

    parser.add_argument('--train_rounds', type=int, default=100,
                        help="number of communication rounds")

    parser.add_argument('--local_ep', type=int, default=5,
                        help="number of local epochs")

    parser.add_argument('--server_lr', type=float, default=1,
                        help='server learning rate')

    parser.add_argument('--base_class', type=int, default=0,
                        help="ground-truth label")

    parser.add_argument('--target_class', type=int, default=5,
                        help="target-label")

    parser.add_argument('--poison_frac', type=float, default=0.4,
                        help="target_class poisoning ratio for backdoor attack")

    # Heterogeneous poisoning intensity for reviewer-facing K-means robustness experiments.
    # fixed: use --poison_frac for all malicious clients.
    # group: assign malicious clients different poisoning ratios from --poison_frac_list by client id.
    parser.add_argument('--poison_hetero_mode', type=str, default='fixed',
                        choices=['fixed', 'group'],
                        help='heterogeneous poisoning intensity mode among malicious clients')

    parser.add_argument('--poison_frac_list', type=str, default='0.2,0.4,0.6',
                        help='comma-separated poisoning ratios used when poison_hetero_mode=group')

    # Poisoning semantics:
    #   - base_to_target: poison_frac is applied ONLY to samples with label==base_class
    #   - all_to_one: poison_frac is applied to ALL non-target samples (label!=target_class)
    parser.add_argument('--poison_mode', type=str, default='all_to_one',
                        choices=['base_to_target', 'all_to_one'],
                        help="how poison_frac is interpreted: base->target ratio or all->target ratio")
    parser.add_argument('--trigger', type=str, default='CBA',
                        choices=['CBA', 'DBA'], help="trigger patterns")

    parser.add_argument('--attack', type=str, default='continuous',
                        choices=['single-shot', 'continuous'],
                        help="attack types(single or continuous)")

    parser.add_argument('--attack_round', type=int, default=0,
                        help="start attacking from round(single-shot)")

    parser.add_argument('--attack_interval', type=int, default=1,
                        help="attack interval rounds(single-shot)")

    parser.add_argument('--data_distribution', type=str, default='non_iid',
                        help="data distribution across agents")

    parser.add_argument('--alpha', type=float, default=0.5,
                        help="dirichlet distribution parameter for data partitioning")

    parser.add_argument('--defense', type=str, default='FedDSG',
                        choices=['FedAvg', 'Krum', 'Median', 'RLR', 'FoolsGold', 'FLAME', 'FLTrust',
                                 'MultiMetrics', 'FedDLAD', 'FLAB', 'FedDSG', 'ANC'],
                        help="defense methods")

    parser.add_argument('--optimizer', type=str, default='SGD',
                        help="gradient optimizer")

    # Client-side optimizer hyperparams (used for CIFAR10/SVHN only; MNIST/FMNIST keep legacy)
    parser.add_argument('--client_lr', type=float, default=0.1,
                        help='client SGD base lr for CIFAR10/SVHN')
    parser.add_argument('--client_wd', type=float, default=5e-4,
                        help='client SGD weight decay for CIFAR10/SVHN')
    parser.add_argument('--client_momentum', type=float, default=0.9,
                        help='client SGD momentum for CIFAR10/SVHN')
    parser.add_argument('--client_nesterov', type=int, default=1,
                        help='use Nesterov for CIFAR10/SVHN SGD (1/0)')
    parser.add_argument('--client_cosine', type=int, default=1,
                        help='use cosine lr schedule across local steps for CIFAR10/SVHN (1/0)')

    parser.add_argument('--num_classes', type=int, default=10,
                        help="number of classes in the dataset")

    parser.add_argument('--class_per_agent', type=int, default=10,
                        help="number of classes each client has")

    parser.add_argument('--agent_frac', type=float, default=0.5,
                        help="number of clients participating in each round")

    parser.add_argument('--bs', type=int, default=128,
                        help="local batch size")

    parser.add_argument('--num_workers', type=int, default=0,
                        help="num of workers for multithreading")

    parser.add_argument('--snap', type=int, default=1,
                        help="do inference in every num of snap rounds")

    parser.add_argument('--device', default=torch.device("cuda:1" if torch.cuda.is_available() else "cpu"),
                        help="to use cuda, set to a specific GPU ID.")

    # FLAB debug
    parser.add_argument('--flab_debug', type=int, default=1,
                        help='FLAB debug print level: 0=off, 1=basic summary each round, 2=also compare sign (+delta_bias)')

    parser.add_argument('--flab_score_mode', type=str, default='energy',
                        choices=['energy', 'relative', 'sharpness'],
                        help="FedDSG screening score: energy (default), relative (|min-med|/robust_scale), sharpness (Scheme-A: gap*hhi_norm, bounded [0,1])")

    parser.add_argument('--flab_scale', type=str, default='iqr',
                        choices=['iqr', 'mad'],
                        help='Robust scale used when flab_score_mode=relative')

    parser.add_argument('--flab_eps', type=float, default=1e-12,
                        help='Numerical stability epsilon for FLAB scoring')

    parser.add_argument('--flab_score_cap', type=float, default=0.0,
                        help='Optional cap for energy score (0 disables). Sharpness is naturally bounded.')

    # -------------------------------------------------
    # GDC (Geometric Direction Constraint, used with defense=FedDSG or defense=GDC)
    # -------------------------------------------------

    # -------------------------------------------------
    # Anchor quality experiments
    # -------------------------------------------------
    parser.add_argument('--anc_sample_mode', type=str, default='random',
                        choices=['random', 'balanced', 'dirichlet', 'missing'],
                        help='Anchor sampling mode: random, balanced, dirichlet class imbalance, or missing-class anchor')

    parser.add_argument('--anc_alpha', type=float, default=1.0,
                        help='Dirichlet alpha for anchor class distribution when anc_sample_mode=dirichlet')

    parser.add_argument('--anc_min_per_class', type=int, default=1,
                        help='Minimum anchor samples per class for balanced/dirichlet anchor sampling when possible')

    parser.add_argument('--anc_missing_mode', type=str, default='none',
                        choices=['none', 'non_target_1', 'non_target_3', 'target'],
                        help='Missing-class setting for anc_sample_mode=missing')

    parser.add_argument('--anc', type=str, choices=['true', 'false'], default='true',
                        help='Enable Geometric Direction Constraint (GDC) module (COSW + CONE)')

    parser.add_argument('--anc_ratio', type=float, default=0.05,
                        help='Anchor set ratio sampled uniformly from the TRAIN set')

    parser.add_argument('--anc_ref_batches', type=int, default=20,
                        help='Number of anchor mini-batches used each round to estimate reference direction')

    parser.add_argument('--anc_beta', type=float, default=0.90,
                        help='EMA coefficient for the anchor reference direction')

    parser.add_argument('--anc_cone_scope', type=str, default='bias',
                        choices=['all', 'bias'],
                        help="CONE scope: all=full params, bias=BCONE (bias_range-only)")

    parser.add_argument('--anc_ortho_cap', type=float, default=1.0,
                        help='Orthogonal cap: ||g_perp|| <= cap*||g_parallel||')

    parser.add_argument('--anc_perp_scale', type=float, default=1.0,
                        help='Scale applied to orthogonal component after clipping')

    parser.add_argument('--anc_eps', type=float, default=1e-12,
                        help='epsilon for numerical stability in GDC')

    parser.add_argument('--anc_debug', type=int, default=1,
                        help='GDC debug verbosity (optional)')

# EMA-Guard (recommended): shadow global trajectory updated ONLY by anchor reference,

    # -------------------------------------------------
    parser.add_argument('--ema_guard', type=str, choices=['true', 'false'], default='true',
                        help='Enable EMA-Guard after FedDSG (+optional GDC) (anchor-only trusted track)')

    parser.add_argument('--ema_mu', type=float, default=0.02,
                        help='EMA update rate for shadow params (0..1). Typical: 0.01~0.05')#0.05

    parser.add_argument('--ema_beta', type=float, default=0.20,
                        help='Safety merge ratio (0..1): theta <- (1-beta)*theta + beta*theta_ema. Typical: 0.05~0.20')#0.1

    parser.add_argument('--ema_debug', type=int, default=1,
                        help='EMA-Guard debug verbosity (optional)')
    parser.add_argument('--ema_warmup_rounds', type=int, default=0,
                        help='EMA warm-up rounds. 0 disables warm-up (original behavior). If >0, EMA update/merge are gradually enabled in early rounds.')
    parser.add_argument('--ema_warmup_mode', type=str, default='hard', choices=['linear', 'hard'],
                        help="Warm-up mode for EMA: 'linear' ramps from 0->1 over warmup rounds; 'hard' disables EMA entirely until warmup is over.")

    parser.add_argument('--model', default='CNN', type=str)
    # FedDLAD settings
    parser.add_argument('--bg', type=int, default=12, help="benign group size")
    parser.add_argument('--iqr_scale', type=float, default=0.6, help='scale factor for IQR-based outlier thresholding')
    args = parser.parse_args()
    return args
