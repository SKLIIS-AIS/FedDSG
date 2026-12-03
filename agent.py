import torch
import utils
import copy
import math
from collections import defaultdict
from torch.utils.data import DataLoader
from torch.nn.utils import parameters_to_vector

class Agent():
    def __init__(self, id, args, train_dataset=None, data_idxs=None):
        self.id = id
        self.args = args
        self.train_dataset = utils.DatasetSplit(train_dataset, data_idxs)

        if  self.id < args.num_agents * args.backdoor_frac:
            print("backdoor client: ", self.id)
            print("datasize:", len(data_idxs))
            print("poison_frac_i:", utils.get_client_poison_frac(args, self.id))
            print("------------------")
            utils.poison_dataset(train_dataset, args, data_idxs, record_poisoned=False, agent_idx=self.id)

        else:
            print("benign client：", self.id)
            print("datasize:", len(data_idxs))
            print("------------------")

        self.train_loader = DataLoader(self.train_dataset, batch_size=self.args.bs, shuffle=True,
                                       num_workers=args.num_workers, pin_memory=False)

        self.n_data = len(self.train_dataset)

    def local_train(self, global_model, criterion):
        initial_global_model = copy.deepcopy(global_model.state_dict())
        initial_global_model_params = parameters_to_vector(global_model.parameters()).detach()
        global_model.train()
        data = getattr(self.args, "data", "")

        # -----------------------------
        # Optimizer (dataset-aware)
        # - CIFAR10/SVHN + ResNet: "standard" SGD recipe (lr/momentum/wd/nesterov) + optional cosine
        # - MNIST/FMNIST: keep legacy behavior to avoid changing their baselines
        # -----------------------------
        if self.args.optimizer == 'SGD':
            if data in ("cifar10", "svhn"):
                base_lr = float(getattr(self.args, "client_lr", 0.1))
                wd = float(getattr(self.args, "client_wd", 5e-4))
                mom = float(getattr(self.args, "client_momentum", 0.9))
                nesterov = bool(int(getattr(self.args, "client_nesterov", 1)))
                optimizer = torch.optim.SGD(
                    global_model.parameters(),
                    lr=base_lr,
                    momentum=mom,
                    weight_decay=wd,
                    nesterov=nesterov,
                )

                use_cosine = bool(int(getattr(self.args, "client_cosine", 1)))
                if use_cosine:
                    total_steps = max(1, int(self.args.local_ep) * len(self.train_loader))
                    step_idx = 0

                    def _set_lr(step_i: int):
                        # cosine from base_lr -> 0 across local steps
                        t = min(max(step_i, 0), total_steps)
                        lr = 0.5 * base_lr * (1.0 + math.cos(math.pi * t / total_steps))
                        for pg in optimizer.param_groups:
                            pg["lr"] = lr
                else:
                    step_idx = None
                    _set_lr = None
            else:
                optimizer = torch.optim.SGD(global_model.parameters(), lr=0.01, momentum=0.9, weight_decay=5e-4)
                step_idx = None
                _set_lr = None

        elif self.args.optimizer == 'Adam':
            # Keep your original Adam behavior
            optimizer = torch.optim.Adam(
                global_model.parameters(),
                lr=0.001,
                betas=(0.9, 0.999),
                eps=1e-08,
                weight_decay=5e-4,
                amsgrad=False
            )
            step_idx = None
            _set_lr = None
        class_count = defaultdict(int)
        for _ in range(self.args.local_ep):
            for _, (inputs, labels) in enumerate(self.train_loader):
                if _set_lr is not None:
                    _set_lr(step_idx)
                    step_idx += 1

                optimizer.zero_grad()
                for label in labels:
                    class_count[label.item()] += 1
                inputs, labels = inputs.to(device=self.args.device, non_blocking=True),\
                                 labels.to(device=self.args.device, non_blocking=True)
                outputs = global_model(inputs)
                minibatch_loss = criterion(outputs, labels)
                minibatch_loss.backward()
                optimizer.step()

        with torch.no_grad():
           update = parameters_to_vector(global_model.parameters()).float() - initial_global_model_params
           cur_parameters = parameters_to_vector(global_model.parameters())
        return update, cur_parameters
