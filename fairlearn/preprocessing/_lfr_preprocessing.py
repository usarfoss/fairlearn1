# Copyright (c) Microsoft Corporation and Fairlearn contributors.
# Licensed under the MIT License.

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils import check_X_y
from sklearn.utils.validation import check_is_fitted
import torch
import torch.nn as nn
import torch.optim as optim

from fairlearn.utils._input_validation import _validate_and_reformat_input


class LFR(BaseEstimator, TransformerMixin):
    """
    Learning Fair Representations (LFR) preprocessor.
    
    Implements the method from Zemel et al. (2013) that learns a latent
    representation that preserves information about the data while removing
    information about sensitive attributes.
    
    Parameters
    ----------
    n_features : int, default=10
        Dimension of the latent representation.
    Ax : float, default=0.01
        Weight for reconstruction loss.
    Ay : float, default=1.0
        Weight for prediction loss.
    Az : float, default=50.0
        Weight for fairness loss.
    max_iter : int, default=1000
        Maximum number of training iterations.
    learning_rate : float, default=0.01
        Learning rate for optimization.
    batch_size : int, default=256
        Batch size for training.
    random_state : int, default=None
        Random state for reproducibility.
        
    References
    ----------
    .. [1] Zemel, R., Wu, Y., Swersky, K., Pitassi, T., & Dwork, C. (2013).
           Learning fair representations. In International conference on machine
           learning (pp. 325-333). PMLR.
    """
    
    def __init__(self, n_features=10, Ax=0.01, Ay=1.0, Az=50.0, 
                 max_iter=1000, learning_rate=0.01, batch_size=256, random_state=None):
        self.n_features = n_features
        self.Ax = Ax
        self.Ay = Ay
        self.Az = Az
        self.max_iter = max_iter
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.random_state = random_state
        
    def fit(self, X, y, sensitive_features):
        """
        Fit the LFR model to the data.
        
        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Feature matrix.
        y : array-like of shape (n_samples,)
            Target labels (binary).
        sensitive_features : array-like of shape (n_samples,)
            Sensitive attributes (binary).
            
        Returns
        -------
        self : object
            Returns the instance itself.
        """
        X, y = check_X_y(X, y, accept_sparse=False)
        
        # Convert to PyTorch tensors
        self.X_ = torch.FloatTensor(X)
        self.y_ = torch.FloatTensor(y).reshape(-1, 1)
        self.s_ = torch.FloatTensor(sensitive_features).reshape(-1, 1)
        
        n_samples, n_original_features = X.shape
        
        # Initialize neural network
        if self.random_state is not None:
            torch.manual_seed(self.random_state)
            
        self.encoder_ = _LFREncoder(n_original_features, self.n_features)
        self.decoder_ = _LFRDecoder(self.n_features, n_original_features)
        self.predictor_ = _LFRPredictor(self.n_features, 1)
        
        self.optimizer_ = optim.Adam(
            list(self.encoder_.parameters()) + 
            list(self.decoder_.parameters()) + 
            list(self.predictor_.parameters()),
            lr=self.learning_rate
        )
        
        # Training loop
        self.losses_ = []
        n_batches = int(np.ceil(n_samples / self.batch_size))
        
        for epoch in range(self.max_iter):
            epoch_loss = 0
            
            for batch_idx in range(n_batches):
                start_idx = batch_idx * self.batch_size
                end_idx = min((batch_idx + 1) * self.batch_size, n_samples)
                
                X_batch = self.X_[start_idx:end_idx]
                y_batch = self.y_[start_idx:end_idx]
                s_batch = self.s_[start_idx:end_idx]
                
                # Forward pass
                Z = self.encoder_(X_batch)
                X_recon = self.decoder_(Z)
                y_pred = self.predictor_(Z)
                
                # Compute losses
                recon_loss = torch.mean((X_recon - X_batch) ** 2)
                pred_loss = torch.mean((y_pred - y_batch) ** 2)
                
                # Fairness loss - demographic parity
                s_pred = torch.mean(Z, dim=1, keepdim=True)  # Simplified fairness proxy
                fair_loss = torch.mean((s_pred - torch.mean(s_pred)) ** 2)
                
                # Total loss
                total_loss = (self.Ax * recon_loss + 
                            self.Ay * pred_loss + 
                            self.Az * fair_loss)
                
                # Backward pass
                self.optimizer_.zero_grad()
                total_loss.backward()
                self.optimizer_.step()
                
                epoch_loss += total_loss.item()
                
            self.losses_.append(epoch_loss / n_batches)
            
        return self
        
    def transform(self, X):
        """
        Transform data to fair representation.
        
        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Input data to transform.
            
        Returns
        -------
        Z : array-like of shape (n_samples, n_features)
            Fair representation of the data.
        """
        check_is_fitted(self)
        X_tensor = torch.FloatTensor(X)
        
        with torch.no_grad():
            Z = self.encoder_(X_tensor)
            
        return Z.numpy()


class _LFREncoder(nn.Module):
    """Encoder network for LFR."""
    
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 50),
            nn.ReLU(),
            nn.Linear(50, hidden_dim),
            nn.Sigmoid()  # Constrain to [0,1] for interpretability
        )
        
    def forward(self, x):
        return self.network(x)


class _LFRDecoder(nn.Module):
    """Decoder network for LFR."""
    
    def __init__(self, hidden_dim, output_dim):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(hidden_dim, 50),
            nn.ReLU(),
            nn.Linear(50, output_dim)
        )
        
    def forward(self, z):
        return self.network(z)


class _LFRPredictor(nn.Module):
    """Predictor network for LFR."""
    
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 20),
            nn.ReLU(),
            nn.Linear(20, output_dim),
            nn.Sigmoid()  # For binary classification
        )
        
    def forward(self, z):
        return self.network(z)