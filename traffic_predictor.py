import torch
import numpy as np
import pickle
from torch import nn
import joblib

# مدل LSTM
class LSTMModel(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, num_layers=2, output_size=1):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out

class TrafficPredictor:
    def __init__(self, model_path, scaler_path):
        self.model = LSTMModel()
        self.model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
        self.model.eval()
        self.scaler = joblib.load(scaler_path)

    def predict(self, recent_flows):
        # recent_flows لیستی از 12 مقدار قبلی total_flow
        input_sequence = np.array(recent_flows, dtype=np.float32).reshape(-1, 1)

        input_scaled = self.scaler.transform(input_sequence).reshape(1, -1, 1)
        input_tensor = torch.tensor(input_scaled, dtype=torch.float32)
        with torch.no_grad():
        	output = self.model(input_tensor).item()
        # بازگرداندن مقدار به مقیاس اصلی
        output_rescaled = self.scaler.inverse_transform([[output]])[0][0]
        return output_rescaled

        
        
