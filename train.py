import torch
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
from models.cnn_attention import CNN_Attention
from sklearn.model_selection import train_test_split

device = "cuda" if torch.cuda.is_available() else "cpu"

X = np.load("data/X.npy")
y = np.load("data/y.npy")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y
)

train_ds = TensorDataset(
    torch.tensor(X_train, dtype=torch.float32),
    torch.tensor(y_train, dtype=torch.long)
)
train_dl = DataLoader(train_ds, batch_size=64, shuffle=True)

model = CNN_Attention(X.shape[1]).to(device)
opt = torch.optim.Adam(model.parameters(), lr=0.001)
loss_fn = torch.nn.CrossEntropyLoss()

for epoch in range(15):
    model.train()
    total = 0
    for xb, yb in train_dl:
        xb, yb = xb.to(device), yb.to(device)
        opt.zero_grad()
        preds = model(xb)
        loss = loss_fn(preds, yb)
        loss.backward()
        opt.step()
        total += loss.item()

    print(f"Epoch {epoch+1} | Loss {total:.4f}")

torch.save(model.state_dict(), "engagement_model.pth")
