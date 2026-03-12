import torch
import torch.nn as nn
import torch.nn.functional as F

class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        """
        Args:
            alpha (float or list of float, optional): Weighting factor in range (0,1) to balance
                positive vs negative examples or standard class weights. Default: None.
            gamma (float): Focusing parameter for modulating factor (1-pt). Default: 2.0.
            reduction (str): Specifies the reduction to apply to the output:
                'none' | 'mean' | 'sum'. 'mean': the sum of the output will be divided by
                the number of elements in the output, 'sum': the output will be summed.
                Default: 'mean'.
        """
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.reduction = reduction
        
        if isinstance(alpha, (float, int)): 
            self.alpha = torch.Tensor([alpha, 1-alpha])
        elif isinstance(alpha, list): 
            self.alpha = torch.Tensor(alpha)
        else:
            self.alpha = None

    def forward(self, inputs, targets):
        """
        Args:
           inputs: shape (N, C), logits
           targets: shape (N), ground truth labels
        """
        if self.alpha is not None:
             if self.alpha.device != inputs.device:
                 self.alpha = self.alpha.to(inputs.device)
        
        ce_loss = F.cross_entropy(inputs, targets, reduction='none', weight=self.alpha)
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss
