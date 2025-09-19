import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import  Dataset, DataLoader
import torch.nn.functional as F


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("loading")

# Path to your COMP3710 folder
base_path = "/content/drive/MyDrive/COMP3710"

# Load datasets
X_tr = torch.load(f"{base_path}/X_tr.pt")
X_val = torch.load(f"{base_path}/X_val.pt")
X_ts  = torch.load(f"{base_path}/X_ts.pt")

Y_tr = torch.load(f"{base_path}/Y_tr.pt")
Y_val = torch.load(f"{base_path}/Y_val.pt")
Y_ts = torch.load(f"{base_path}/Y_ts.pt")







#rescale values from 0-255 to 0 to 1
print("preprocessing data")
rescale_factor = 255.0
X_tr = X_tr/rescale_factor
X_val = X_val/rescale_factor
X_ts =  X_ts/rescale_factor

unique_vals = torch.unique(Y_ts)
Y_tr = torch.searchsorted(unique_vals, Y_tr).long()
Y_val = torch.searchsorted(unique_vals, Y_val).long()
Y_ts = torch.searchsorted(unique_vals, Y_ts).long()





class Bottle_Neck(torch.nn.Module):
    def __init__(self,C_in,C_out,drop_out):
        super().__init__()
        self.block = torch.nn.Sequential(
                    torch.nn.Conv2d(in_channels=C_in,out_channels=C_out,kernel_size=3,padding=1),
                    torch.nn.BatchNorm2d(C_out),
                    torch.nn.ReLU(),
                    torch.nn.Dropout2d(drop_out),

                    torch.nn.Conv2d(in_channels=C_in,out_channels=C_out,kernel_size=3,padding=1),
                    torch.nn.BatchNorm2d(C_out),
                    torch.nn.ReLU(),
                    torch.nn.Dropout2d(drop_out),

                    torch.nn.Conv2d(in_channels=C_in,out_channels=C_out,kernel_size=3,padding=1),
                    torch.nn.BatchNorm2d(C_out),
                    torch.nn.ReLU(),
                    torch.nn.Dropout2d(drop_out))

    def forward(self,x):
        output = self.block(x)
        return output


class Encoder_Block(torch.nn.Module):
    def __init__(self,C_in,C_out,drop_out):
        super().__init__()
        self.block = torch.nn.Sequential(torch.nn.Conv2d(in_channels=C_in,out_channels=C_out,kernel_size=3
                                                        ,padding=1),
                    torch.nn.BatchNorm2d(C_out),
                    torch.nn.ReLU(),
                    torch.nn.Dropout2d(drop_out))
    def forward(self,x):
        output = self.block(x)
        return output
class Decoder_Block(torch.nn.Module):
    def __init__(self,C_in,Encoder_in,C_out1,C_out2,drop_out):
        super().__init__()
        self.block1 = torch.nn.Sequential(torch.nn.Conv2d(
                            in_channels=C_in+Encoder_in,out_channels=C_out1,kernel_size=3
                                                        ,padding=1),
                    torch.nn.BatchNorm2d(C_out1),
                    torch.nn.ReLU(),
                    torch.nn.Dropout2d(drop_out))
        self.block2 =  torch.nn.Sequential(torch.nn.Conv2d(
                            in_channels=C_out1,out_channels=C_out2,kernel_size=3
                                                        ,padding=1),
                    torch.nn.BatchNorm2d(C_out2),
                    torch.nn.ReLU(),
                    torch.nn.Dropout2d(drop_out))
    def forward(self,decoder_in,encoder_in):
        input1 = torch.cat([decoder_in,encoder_in],dim=1)
        input2 = self.block1(input1)
        output = self.block2(input2)
        return output


class UNET(torch.nn.Module):
    def __init__(self,dropout):
        super().__init__()
        self.down_size = torch.nn.MaxPool2d(kernel_size=2,stride=2)
        self.up_size = torch.nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.channel_compressor  = torch.nn.Conv2d(in_channels=8,out_channels=4,kernel_size=1)

        #in nx1x256x256 out nx16x256x256
        self.eblock1 = Encoder_Block(C_in=1,C_out=16,drop_out=dropout)
        #in nx16x128x128 out nx32x128x128
        self.eblock2 = Encoder_Block(C_in=16,C_out=32,drop_out=dropout)
        #in nx32x64x64 out nx64x64x64
        self.eblock3 = Encoder_Block(C_in=32,C_out=64,drop_out=dropout)
        #in nx64x32x32 out nx128x32x32
        self.eblock4 = Encoder_Block(C_in=64,C_out=128,drop_out=dropout)
        #in nx128x16x16 out nx256x16x16
        self.eblock5 =  Encoder_Block(C_in=128,C_out=256,drop_out=dropout)

        #in nx256x8x8 out nx256x8x8
        self.bottle_neck = Bottle_Neck(C_in=256,C_out=256,drop_out=dropout)

        #in nx256x16x16 , nx256x16x16 out nx128x16x16
        self.dblock1 = Decoder_Block(C_in=256,Encoder_in=256,C_out1=256,C_out2=128,drop_out=dropout)
        #in nx128x32x32 , nx128x32x32 out nx64x32x32
        self.dblock2 = Decoder_Block(C_in=128,Encoder_in=128,C_out1=128,C_out2=64,drop_out=dropout)
        #in nx64x64x64 , nx64x64x64 out nx32x64x64
        self.dblock3 = Decoder_Block(C_in=64,Encoder_in=64,C_out1=64,C_out2=32,drop_out=dropout)
        #in nx32x128x128 , nx32x128x128 out nx16x128x128
        self.dblock4 = Decoder_Block(C_in=32,Encoder_in=32,C_out1=32,C_out2=16,drop_out=dropout)
        #in nx16x256x256 , nx16x256x256 out nx8x256x256
        self.dblock5 = Decoder_Block(C_in=16,Encoder_in=16,C_out1=16,C_out2=8,drop_out=0)




    def forward(self,x):

        e1 = self.eblock1(x)
        e2 = self.eblock2(self.down_size(e1))
        e3 = self.eblock3(self.down_size(e2))
        e4 = self.eblock4(self.down_size(e3))
        e5 = self.eblock5(self.down_size(e4))

        out = self.bottle_neck(self.down_size(e5))

        d1 = self.dblock1(self.up_size(out),e5)
        d2 = self.dblock2(self.up_size(d1),e4)
        d3 = self.dblock3(self.up_size(d2),e3)
        d4 = self.dblock4(self.up_size(d3),e2)
        d5 = self.dblock5(self.up_size(d4),e1)

        out = self.channel_compressor(d5)
        if self.training:
            return out
        else:
            pred_classes = out.argmax(dim=1)
            # convert to one-hot
            pred_onehot = torch.nn.functional.one_hot(pred_classes, num_classes=4)
            pred_onehot = pred_onehot.permute(0, 3, 1, 2).float()
            return pred_onehot




class DatasetWrapper(Dataset):
    def __init__(self, X, y):
        self.X, self.y = X, y

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

class DiceLoss(torch.nn.Module):
    def __init__(self, num_classes, epsilon=1e-6):
        super().__init__()
        self.num_classes = num_classes
        self.epsilon = epsilon

    def forward(self, pred, target):
        """
        Args:
            pred: (N, C, H, W) logits from network
            target: (N, H, W) ground-truth labels (integer class indices)
        Returns:
            dice_loss: scalar tensor
        """
        # Convert logits to probabilities
        pred_probs = F.softmax(pred, dim=1)  # (N, C, H, W)

        # One-hot encode target
        target_onehot = F.one_hot(target, num_classes=self.num_classes).permute(0, 3, 1, 2).float()  # (N, C, H, W)

        # Flatten spatial dims
        pred_flat = pred_probs.view(pred_probs.size(0), self.num_classes, -1)
        target_flat = target_onehot.view(target_onehot.size(0), self.num_classes, -1)

        # Compute intersection and union
        intersection = (pred_flat * target_flat).sum(-1)  # (N, C)
        union = pred_flat.sum(-1) + target_flat.sum(-1)  # (N, C)

        dice_per_sample = (2 * intersection + self.epsilon) / (union + self.epsilon)  # (N, C)
        dice_per_class = dice_per_sample.mean(0)  # average over batch -> (C,)
        mean_dice = dice_per_class.mean()  # average over all classes

        # Dice **loss**: maximize dice → minimize 1 - dice
        return 1.0 - mean_dice


def test_accuracy(pred, actual, num_classes):
    """
    Compute per-class Dice coefficient and mean Dice for a batch.

    Args:
        pred: (N,H,W) integer class predictions OR (N,C,H,W) logits/probabilities
        actual: (N,H,W) integer ground-truth labels
        num_classes: total number of classes C

    Returns:
        per_class_dice: tensor of shape (C,) with DSC per class
        mean_dice: scalar mean DSC across classes
    """
    epsilon = 1e-6

    # If pred is logits/probs (N,C,H,W), convert to predicted classes
    if pred.dim() == 4:
        pred_classes = pred.argmax(dim=1)  # (N,H,W)
    else:
        pred_classes = pred

    # One-hot encode both pred and actual: (N,C,H,W)
    pred_onehot =  torch.nn.functional.one_hot(pred_classes, num_classes=num_classes).permute(0, 3, 1, 2).float()
    actual_onehot =  torch.nn.functional.one_hot(actual, num_classes=num_classes).permute(0, 3, 1, 2).float()

    # Flatten spatial dims: (N,C,H*W)
    pred_flat = pred_onehot.view(pred_onehot.size(0), pred_onehot.size(1), -1)
    actual_flat = actual_onehot.view(actual_onehot.size(0), actual_onehot.size(1), -1)

    # Compute intersection & union per class
    intersection = (pred_flat * actual_flat).sum(-1)  # (N,C)
    union = pred_flat.sum(-1) + actual_flat.sum(-1)  # (N,C)

    dice_per_sample = (2 * intersection + epsilon) / (union + epsilon)  # (N,C)
    per_class_dice = dice_per_sample.mean(0)  # average over batch -> (C,)
    mean_dice = per_class_dice.mean()  # average over all classes

    return per_class_dice, mean_dice

def evaluate(u_net: UNET,X_,Y_):
    with torch.no_grad():
        total_per_class_accuracy = None
        loader = torch.utils.data.DataLoader(DatasetWrapper(X_,Y_), batch_size=12, shuffle=False)
        n = 0
        for X,Y in loader:
            X = X.to(device)
            Y = Y.to(device)
            pred = u_net(X)
            per_class_accuracy,_ = test_accuracy(pred,Y,4)
            if total_per_class_accuracy is not None:
                total_per_class_accuracy += per_class_accuracy
            else:
                total_per_class_accuracy = per_class_accuracy
            n += 1
        for i, acc in enumerate(total_per_class_accuracy):
            print(f"class {i} accuracy: {acc/n}")




def train_loop(lr: float,weight_decay: float,epochs:int,b_size:int,u_net:torch.nn.Module,stop_val = None):
    u_net = u_net.to(device)
    optimizer = torch.optim.Adam(u_net.parameters(),lr =lr,weight_decay=weight_decay)
    train_loader = torch.utils.data.DataLoader(DatasetWrapper(X_tr,Y_tr), batch_size=b_size, shuffle=True)

    loss_function = DiceLoss(4)
    batch_losses = []

    for epoch in range(epochs):
        print(f"epoch {epoch}",flush=True)
        for X_batch,Y_batch in train_loader:
            X_batch = X_batch.to(device)
            actual = Y_batch.to(device)
            optimizer.zero_grad()
            pred_y = u_net(X_batch)
            loss = loss_function(pred_y,actual)
            batch_losses.append(loss.item())

            loss.backward()
            optimizer.step()

        if epoch%3 == 0:
            u_net.eval()
            evaluate(u_net,X_val,Y_val)
            u_net.train()
    return batch_losses

lr = 0.005
weight_decay = 0.01
batch_size = 25
dropout = 0.1
epochs = 10

u_net = UNET(dropout)
print("training...")

batch_losses = train_loop(lr,weight_decay,epochs,batch_size,u_net)

print("done!",flush=True)
plt.plot(range(len(batch_losses)),batch_losses)
plt.xlabel("batch runs")
plt.ylabel("dice loss")
plt.show()
plt.close()
print("testing",flush=True)
u_net.eval()
evaluate(u_net,X_ts,Y_ts)

torch.save(u_net, f"{base_path}/UNET.pth")