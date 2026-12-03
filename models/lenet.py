'''LeNet in PyTorch.'''
import torch.nn as nn
import torch.nn.functional as F

from models.spectral_normalization.spectral_norm_conv_inplace import spectral_norm_conv
from models.spectral_normalization.spectral_norm_fc import spectral_norm_fc

# The embedding architecture returns the 
# output of the penultimate layer
class LeNetEmbed(nn.Module):
    def __init__(self,embedding_dim=84,noRelu=False):
        super(LeNetEmbed, self).__init__()
        
        self.conv1 = nn.Conv2d(1, 6, 5)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.fc1   = nn.Linear(16*4*4, 120)
        self.fc2   = nn.Linear(120, embedding_dim)
        self.final_activ = nn.Identity() if noRelu else nn.ReLU()
        
    def forward(self, x):
        out = F.relu(self.conv1(x))
        out = F.max_pool2d(out, 2)
        out = F.relu(self.conv2(out))
        out = F.max_pool2d(out, 2)
        out = out.view(out.size(0), -1)
        out = F.relu(self.fc1(out))
        out = self.final_activ(self.fc2(out))
        return out  
    
class LeNet(nn.Module):
    def __init__(self,embedding_dim, classifier,noRelu=False):
        super(LeNet, self).__init__()
        self.embed = LeNetEmbed(embedding_dim=embedding_dim, noRelu=noRelu)
        self.classifier = classifier

    def forward(self, x):
        out = self.embed(x)
        out = self.classifier(out)
        return out

    def conf(self,x):
        out = self.embed(x)
        if hasattr(self.classifier,'conf'):
            return self.classifier.conf(out)
        return F.softmax(self.classifier(out),dim=1)
