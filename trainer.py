import torch
import numpy as np
from pigmento import pnt

from loader.env import Env
from loader.symbols import Symbols
from tester import Tester
from utils import bars
from utils.config_init import CommandInit
from utils.meaner import Meaner
from utils.metrics import MetricPool
from utils.monitor import Monitor
from torch.optim.lr_scheduler import _LRScheduler


class AdaptiveWarmupScheduler(_LRScheduler):
    """自适应学习率预热调度器"""

    def __init__(self, optimizer, warmup_steps, base_lr, last_epoch=-1):
        self.warmup_steps = warmup_steps
        self.base_lr = base_lr
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        if self.last_epoch < self.warmup_steps:
            # 自适应调整：添加0.1的偏移避免初始学习率太小
            lr_scale = min((self.last_epoch / max(1, self.warmup_steps)) + 0.1, 1.0)
            return [self.base_lr * lr_scale for _ in self.base_lrs]
        return self.base_lrs



class Trainer(Tester):

    def __init__(self, config):
        super().__init__(config)
        self.model = build_model(args)  # 假设原有这样的模型构建代码
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=args.lr)

        # 添加warmup调度器
        total_steps = len(self.train_loader) * args.epochs
        self.warmup_steps = int(args.warmup_proportion * total_steps)
        self.scheduler = AdaptiveWarmupScheduler(
            self.optimizer,
            warmup_steps=self.warmup_steps,
            base_lr=args.lr
        )
        # 修复：安全访问 augment 配置
        self.augment = False
        self.augment_config = {}

        # Step 1: 检查 config.data 是否存在
        if hasattr(self.config, 'data'):
            data_config = self.config.data

            # Step 2: 检查 data 是否有 augment 属性
            if hasattr(data_config, 'augment'):
                augment_config = data_config.augment

                # Step 3: 检查 augment 是否有 enabled 属性
                if hasattr(augment_config, 'enabled'):
                    self.augment = augment_config.enabled

                # Step 4: 将 augment 配置转换为字典
                self.augment_config = {}
                if hasattr(augment_config, 'columns'):
                    self.augment_config['columns'] = augment_config.columns
                if hasattr(augment_config, 'noise_scale'):
                    self.augment_config['noise_scale'] = augment_config.noise_scale
                if hasattr(augment_config, 'mask_prob'):
                    self.augment_config['mask_prob'] = augment_config.mask_prob

    def simple_evaluate(self, dev_bar: bars.Bar):
        loader = self.manager.get_dev_loader(augment=False)
        meaner = Meaner()

        for step, batch in enumerate(bar := dev_bar(loader, disable=self.disable_tqdm)):
            with torch.no_grad():
                loss = self.legommender(batch=batch)
            bar.set_postfix_str(f'loss: {meaner(loss.item()):.4f}')

        return dict(loss=meaner.mean), meaner.mean

    def dev(self, dev_bar: bars.Bar):
        loader = self.manager.get_dev_loader()

        # 从配置文件中加载多个评估指标
        metrics_config = self.exp.store.metrics if hasattr(self.exp.store, 'metrics') else [self.exp.store.metric]
        metric_pool = MetricPool.parse(metrics_config)

        # 获取预测结果和真实标签
        predicted_scores, true_labels, groups = self.get_predictions_and_labels(loader)

        # 计算多个评估指标
        results = metric_pool.calculate(predicted_scores, true_labels, groups)
        #print("Evaluation Results:", results)  # 调试输出

        # 确保 self.exp.store.metric 存在于 results 中
        if self.exp.store.metric not in results:
            raise KeyError(
                f"Metric '{self.exp.store.metric}' not found in results. Available metrics: {list(results.keys())}")

        return results, results[self.exp.store.metric]

    def get_predictions_and_labels(self, loader):
        predicted_scores = []
        true_labels = []
        groups = []

        for batch in loader:
            with torch.no_grad():
                scores = self.legommender(batch=batch)
                labels = batch[self.manager.cm.label_col].cpu().numpy()
                group = batch[self.manager.cm.group_col].cpu().numpy()

                # 将 scores 转换为 NumPy 数组并展平（如果是多维）
                scores_np = scores.cpu().numpy().flatten()  # 展平为一维数组
                labels_np = labels.flatten()
                group_np = group.flatten()

                predicted_scores.append(scores_np)
                true_labels.append(labels_np)
                groups.append(group_np)

        # 合并所有批次的数组
        predicted_scores = np.concatenate(predicted_scores)
        true_labels = np.concatenate(true_labels)
        groups = np.concatenate(groups)

        return predicted_scores, true_labels, groups

    def train_epoch(self, epoch):
        for batch in self.train_loader:
            # 动态调整损失权重
            current_ratio = min(epoch / 10, 1.0)  # 逐步增加难样本比例
            self.sampler.update_hard_ratio(current_ratio)

            # 获取难负样本
            neg_samples = self.sampler.sample(batch['pos_items'], self.config.n_neg)

            # 模型前向
            outputs = self.model(batch, neg_samples)

            # 多任务损失
            loss = self.model.compute_loss(outputs, batch)

            # 添加NDCG直接优化
            if epoch > 5:  # 预热阶段后再加入
                ndcg_loss = 1 - ndcg_at_k(batch['labels'], outputs['scores'])
                loss += 0.3 * ndcg_loss

            # 反向传播
            loss.backward()
            # 在优化器step之后添加
            self.scheduler.step()

            # 可以添加学习率日志记录
            if step % 100 == 0:
                self.logger.info(f'Current lr: {self.scheduler.get_last_lr()[0]}')

    def train(self):
        monitor = Monitor(
            patience=self.exp.store.patience,
            minimize=Env.simple_dev or MetricPool.is_minimize(self.exp.store.metric)
        )

        dev_func = self.simple_evaluate if Env.simple_dev else self.dev

        train_steps = len(self.manager.train_set) // self.exp.policy.batch_size
        accumulate_step = 0
        accumulate_batch = self.exp.policy.accumulate_batch or 1

        check_interval = self.exp.policy.check_interval
        if check_interval and check_interval < 0:
            check_interval = max(train_steps // (-check_interval), 1)

        meaner = Meaner()
        loader = self.manager.get_train_loader()
        self.optimizer.zero_grad()
        for epoch in range(self.exp.policy.epoch):
            self.legommender.train()
            self.manager.setup(Symbols.train)
            for step, batch in enumerate(bar := bars.TrainBar(epoch=epoch)(loader, disable=self.disable_tqdm)):
                loss = self.legommender(batch=batch)
                loss.backward()

                bar.set_postfix_str(f'loss: {meaner(loss.item()):.4f}')

                accumulate_step += 1
                if accumulate_step == accumulate_batch:
                    self.optimizer.step()
                    self.scheduler.step()
                    self.optimizer.zero_grad()
                    accumulate_step = 0

                if check_interval and (step + 1) % check_interval == 0:
                    self.log_interval(epoch, step, meaner.mean)

                if self.exp.policy.epoch_batch:
                    if self.exp.policy.epoch_batch < 0:  # step part
                        if step > max(train_steps // (-self.exp.policy.epoch_batch), 1):
                            break
                    else:
                        if step > self.exp.policy.epoch_batch:
                            break

            dev_bar = bars.DevBar(epoch=epoch, train_loss=meaner.mean)
            dev_results, monitor_metric = dev_func(dev_bar)
            self.log_epoch(epoch, dev_results)

            action = monitor.push(monitor_metric)
            if action is Symbols.stop:
                pnt('Early stop')
                break
            elif action is Symbols.best:
                self.save()

        pnt('Training Ended')

    def run(self):
        self.init_optimizer()
        self.init_scheduler()
        self.load()
        self.train()
        self.load(Env.path_hub.signature)
        self.test()


if __name__ == '__main__':
    configuration = CommandInit(
        required_args=['data', 'model'],
        default_args=dict(
            embed='config/embed/null.yaml',
            exp='config/exp/default.yaml',
            hidden_size=256,
            item_hidden_size='${hidden_size}$',
            item_page_size=64,
        ),
    ).parse()

    trainer = Trainer(config=configuration)
    trainer.run()