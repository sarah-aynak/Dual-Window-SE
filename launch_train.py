import sagemaker
from sagemaker.pytorch import PyTorch

# IAM role that SageMaker can assume
role = "arn:aws:iam::634488301429:role/service-role/AmazonSageMaker-ExecutionRole-20250817T225272"
previous_model_artifact = (
    "s3://sagemaker-us-east-1-634488301429/pytorch-training-2025-09-30-16-58-13-434/output/model.tar.gz"
)
# Where your code is (local folder with train.py, loss.py, DNN.py, etc.)
source_dir = "."

# Your training job definition
estimator = PyTorch(
    entry_point="train.py",           # main script
    source_dir=source_dir,            # directory with your code
    role=role,
    framework_version="2.6.0",        # PyTorch version
    py_version="py312",               # Python version
    instance_type="ml.g5.4xlarge",   # GPU machine
    instance_count=1,
    use_spot_instances=True,
    max_run=432000,
    max_wait=1800000,
    checkpoint_s3_uri="s3://my-dualwindow-data/checkpoints/",   # now added
    checkpoint_local_path="/opt/ml/checkpoints",
    hyperparameters={
        "config": "./config/train.yaml"   # pass in your config
    }
)

estimator.fit(
    inputs={
        "train_noisy": "s3://my-dualwindow-data/noisy_trainset_28spk_wav/",
        "train_clean": "s3://my-dualwindow-data/clean_trainset_28spk_wav/"
    }
)
