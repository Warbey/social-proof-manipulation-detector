import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import joblib
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import DoubleTensorType
import onnxmltools

# Generate dummy data for social proof manipulation detection
def generate_dummy_manipulation_data(n_samples=900):
    np.random.seed(42)
    # 0 = Normal, 1 = Manipulation detected
    manipulation = np.random.choice([0, 1], n_samples, p=[0.75, 0.25])
    
    data = {
        'tx_count_1h_spike': np.random.uniform(0, 25, n_samples) * np.where(manipulation == 1, 1.0, 0.4),
        'unique_wallets_1h': np.random.randint(5, 800, n_samples),
        'volume_concentration': np.random.uniform(0.1, 0.95, n_samples) * np.where(manipulation == 1, 1.0, 0.6),
        'timing_cluster_score': np.random.uniform(0.0, 1.0, n_samples) * manipulation,
        'wallet_age_diversity': np.random.uniform(0.05, 1.0, n_samples),
        'cross_chain_flow': np.random.uniform(0, 0.8, n_samples),
        'repeat_tx_pattern': np.random.uniform(0.0, 1.0, n_samples) * manipulation,
    }
    
    df = pd.DataFrame(data)
    df['manipulation_detected'] = manipulation
    return df

df = generate_dummy_manipulation_data()
features = ['tx_count_1h_spike', 'unique_wallets_1h', 'volume_concentration',
            'timing_cluster_score', 'wallet_age_diversity', 'cross_chain_flow',
            'repeat_tx_pattern']

pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('classifier', RandomForestClassifier(n_estimators=70, max_depth=9, random_state=42))
])

pipeline.fit(df[features], df['manipulation_detected'])

joblib.dump(pipeline, 'manipulation_detector_pipeline.pkl')

n_features = len(features)
initial_type = [('float_input', DoubleTensorType([None, n_features]))]
onnx_model = convert_sklearn(pipeline, initial_types=initial_type, target_opset=17)
onnxmltools.utils.save_model(onnx_model, 'social_proof_manipulation_detector.onnx')

print("✅ Social Proof Manipulation Detector trained and exported successfully!")
print("ONNX file: social_proof_manipulation_detector.onnx")
print("Example predictions:", pipeline.predict(df[features][:5]))