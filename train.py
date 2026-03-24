import torch
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import KFold
import numpy as np
import os


# ==========================================
# 指标计算函数
# ==========================================
def compute_metrics(pred, target):
    """
    pred, target: torch tensors, shape [N, C, L] 或 [N, L]
    返回 dict: NCC, NRMSE, SNR, Error
    """
    pred = pred.detach().cpu().numpy()
    target = target.detach().cpu().numpy()
    N = target.shape[-1]

    # Flatten: [N*C, L]
    if pred.ndim == 3:
        pred = pred.reshape(-1, N)
        target = target.reshape(-1, N)

    metrics = {'NCC': [], 'NRMSE': [], 'SNR': [], 'Error': []}

    for i in range(pred.shape[0]):
        x = target[i]
        y = pred[i]
        # NCC
        ncc = np.corrcoef(x, y)[0, 1]
        # NRMSE
        nrmse = np.sqrt(np.mean((y - x) ** 2)) / (np.max(x) - np.min(x) + 1e-8)
        # SNR
        snr = 10 * np.log10(np.sum(x ** 2) / (np.sum((x - y) ** 2) + 1e-8))
        # Error
        error = np.mean(np.abs(y - x))

        metrics['NCC'].append(ncc)
        metrics['NRMSE'].append(nrmse)
        metrics['SNR'].append(snr)
        metrics['Error'].append(error)

    # 平均指标
    return {k: np.mean(v) for k, v in metrics.items()}


# ==========================================
# 五折交叉验证训练
# ==========================================
def train_with_kfold(train_dataset,
                     model_class,
                     model_kwargs,
                     loss_fn,
                     optimizer_class,
                     optimizer_kwargs,
                     num_epochs=100,
                     batch_size=64,
                     k=5,
                     device='cuda',
                     save_dir='checkpoints'):

    os.makedirs(save_dir, exist_ok=True)

    kf = KFold(n_splits=k, shuffle=True, random_state=42)
    fold_results = []

    for fold, (train_idx, val_idx) in enumerate(kf.split(train_dataset)):
        print(f"\n{'=' * 40}")
        print(f"Fold {fold + 1}/{k}")
        print(f"{'=' * 40}")

        train_subset = Subset(train_dataset, train_idx)
        val_subset = Subset(train_dataset, val_idx)

        train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False)

        model = model_class(**model_kwargs).to(device)
        optimizer = optimizer_class(model.parameters(), **optimizer_kwargs)

        best_val_loss = float('inf')
        best_model_path = os.path.join(save_dir, f"{model_class.__name__}_fold{fold + 1}_best.pth")

        for epoch in range(num_epochs):
            # ===================== Train =====================
            model.train()
            train_loss = 0.0
            for noisy, clean in train_loader:
                noisy = noisy.to(device)
                clean = clean.to(device)

                optimizer.zero_grad()
                output = model(noisy)
                loss = loss_fn(output, clean)
                loss.backward()
                optimizer.step()

                train_loss += loss.item() * noisy.size(0)
            train_loss /= len(train_subset)

            # ===================== Validate =====================
            model.eval()
            val_loss = 0.0
            all_pred = []
            all_target = []

            with torch.no_grad():
                for noisy, clean in val_loader:
                    noisy = noisy.to(device)
                    clean = clean.to(device)

                    output = model(noisy)
                    loss = loss_fn(output, clean)
                    val_loss += loss.item() * noisy.size(0)

                    all_pred.append(output)
                    all_target.append(clean)

            val_loss /= len(val_subset)
            all_pred = torch.cat(all_pred, dim=0)
            all_target = torch.cat(all_target, dim=0)

            # 计算 NCC / NRMSE / SNR / Error
            metrics = compute_metrics(all_pred, all_target)

            print(f"Epoch {epoch+1:3d}/{num_epochs} | "
                  f"Train: {train_loss:.6f} | Val: {val_loss:.6f} | "
                  f"NCC: {metrics['NCC']:.4f} | NRMSE: {metrics['NRMSE']:.4f} | "
                  f"SNR: {metrics['SNR']:.2f} | Error: {metrics['Error']:.4f}")

            # 保存最佳模型
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(model.state_dict(), best_model_path)

        print(f"Best Val Loss Fold {fold + 1}: {best_val_loss:.6f}")
        fold_results.append(best_val_loss)

    avg_val_loss = np.mean(fold_results)
    print(f"\nAverage validation loss across {k} folds: {avg_val_loss:.6f}")

    return avg_val_loss


# ==========================================
# 主程序示例
# ==========================================
if __name__ == "__main__":
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    from datasets.Dataset import EMGDataset
    from models.ResDAE import ResDAE
    from models.ResNet1D import ResNet1D
    from models.DnCNN import DnCNN
    from models.DAE import DAE

    model_class = ResDAE

    # 直接加载保存好的训练集 .pt 文件
    train_dataset = EMGDataset(load_path="datasets/train_dataset.pt")

    # ===================== 训练 =====================
    avg_val_loss = train_with_kfold(
        train_dataset,
        model_class=model_class,
        model_kwargs={},
        loss_fn=torch.nn.MSELoss(),
        optimizer_class=torch.optim.Adam,
        optimizer_kwargs={'lr': 1e-3},
        num_epochs=200,
        batch_size=64,
        k=5,
        device=device,
        save_dir='checkpoints'
    )