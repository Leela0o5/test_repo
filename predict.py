from ultralytics import YOLO
import yaml
from pathlib import Path
import shutil
import os

def load_config(config_path='config.yaml'):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def predict_test_set(model_path, test_dir, output_dir, config):
    """Generate predictions on test set"""
    model = YOLO(model_path)
    print(f"Loaded model: {model_path}")
    
    # Predict
    results = model.predict(
        source=test_dir,
        save_txt=True,
        save_conf=True,
        conf=config['inference']['confidence_threshold'],
        iou=config['inference']['iou_threshold'],
        augment=config['inference']['tta'],
        project=output_dir,
        name='test_predictions',
        device=config['training']['device'],
        verbose=False
    )
    
    print(f"Predictions saved to: {output_dir}/test_predictions/labels")
    return f"{output_dir}/test_predictions/labels"

def format_submission(pred_dir, submission_dir):
    """Format predictions for submission"""
    
    # Create submission directory
    Path(submission_dir).mkdir(parents=True, exist_ok=True)
    pred_output = Path(submission_dir) / 'predictions'
    pred_output.mkdir(exist_ok=True)
    
    # Copy and verify format
    pred_files = list(Path(pred_dir).glob('*.txt'))
    print(f"Formatting {len(pred_files)} prediction files...")
    
    for pred_file in pred_files:
        with open(pred_file, 'r') as f:
            lines = f.readlines()
        
        # Verify format: class x y w h conf
        formatted_lines = []
        for line in lines:
            parts = line.strip().split()
            if len(parts) >= 6:
                formatted_lines.append(' '.join(parts) + '\n')
        
        # Save
        output_file = pred_output / pred_file.name
        with open(output_file, 'w') as f:
            f.writelines(formatted_lines)
    
    # Create zip
    shutil.make_archive(
        str(Path(submission_dir) / 'submission'),
        'zip',
        submission_dir,
        'predictions'
    )
    
    zip_path = Path(submission_dir) / 'submission.zip'
    size_mb = zip_path.stat().st_size / (1024 * 1024)
    
    print(f"Created: {zip_path}")
    print(f"Size: {size_mb:.2f} MB")
    print(f"Contains: {len(pred_files)} prediction files")
    
    return zip_path

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Generate Test Predictions')
    parser.add_argument('--config', type=str, default='config.yaml')
    parser.add_argument('--model', type=str, required=True,
                       help='Path to trained model (.pt file)')
    parser.add_argument('--test_dir', type=str, required=True,
                       help='Path to test images directory')
    parser.add_argument('--output', type=str, default='./submission',
                       help='Output directory for submission')
    
    args = parser.parse_args()
    

    config = load_config(args.config)
    
    # Generate predictions
    pred_dir = predict_test_set(
        model_path=args.model,
        test_dir=args.test_dir,
        output_dir='./predictions',
        config=config
    )
    
    # Format for submission
    submission_zip = format_submission(pred_dir, args.output)
    
   
    print(f" File: {submission_zip}")
