from ultralytics import YOLO
import yaml
import os
import argparse
from pathlib import Path

def load_config(config_path='config.yaml'):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def setup_dataset_config(data_root, output_path='data.yaml'):
    data_config = {
        'path': data_root,
        'train': 'train/images',
        'val': 'val/images',
        'test': 'test/images',
        'names': {
            0: 'Longitudinal Crack',
            1: 'Transverse Crack',
            2: 'Alligator Crack',
            3: 'Other Corruption',
            4: 'Pothole'
        }
    }
    
    with open(output_path, 'w') as f:
        yaml.dump(data_config, f, default_flow_style=False)
    
    print(f"Created {output_path}")
    return output_path

def train_model(config):
    # Setup data config
    data_yaml = setup_dataset_config(
        data_root=config['dataset']['path'],
        output_path='data.yaml'
    )
    
    # Load model
    model = YOLO(config['model']['architecture'])
    print(f"Loaded model: {config['model']['architecture']}")
    
    # Train
    results = model.train(
        data=data_yaml,
        epochs=config['training']['epochs'],
        imgsz=config['training']['image_size'],
        batch=config['training']['batch_size'],
        device=config['training']['device'],
        
        
        project=config['output']['results_dir'],
        name=config['output']['experiment_name'],
        
        # Augmentation
        augment=config['augmentation']['enabled'],
        hsv_h=config['augmentation']['hsv_h'],
        hsv_s=config['augmentation']['hsv_s'],
        hsv_v=config['augmentation']['hsv_v'],
        degrees=config['augmentation']['degrees'],
        translate=config['augmentation']['translate'],
        scale=config['augmentation']['scale'],
        flipud=config['augmentation']['flipud'],
        fliplr=config['augmentation']['fliplr'],
        mosaic=config['augmentation']['mosaic'],
        mixup=config['augmentation']['mixup'],
        
        # Optimizer
        optimizer=config['training']['optimizer'],
        lr0=config['training']['learning_rate'],
        lrf=config['training']['final_lr_ratio'],
        momentum=config['training']['momentum'],
        weight_decay=config['training']['weight_decay'],
        warmup_epochs=config['training']['warmup_epochs'],
        

        patience=config['training']['patience'],
        save=True,
        plots=True,
        verbose=True,
        workers=config['training']['workers']
    )
    
    print("Training complete!")
    return results

def validate_model(model_path, data_yaml):
    """Validate trained model"""
    model = YOLO(model_path)
    metrics = model.val(data=data_yaml)
    
    print("\n" + "="*50)
    print("VALIDATION RESULTS")
    print("="*50)
    print(f"mAP50:     {metrics.box.map50:.4f}")
    print(f"mAP50-95:  {metrics.box.map:.4f}")
    print(f"Precision: {metrics.box.mp:.4f}")
    print(f"Recall:    {metrics.box.mr:.4f}")
    print("="*50 + "\n")
    
    return metrics

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train Road Damage Detection Model')
    parser.add_argument('--config', type=str, default='config.yaml',
                       help='Path to config file')
    parser.add_argument('--validate', action='store_true',
                       help='Run validation after training')
    
    args = parser.parse_args()
    

    config = load_config(args.config)
    
    # Train
    results = train_model(config)
    
    # Validate
    if args.validate:
        best_model = f"{config['output']['results_dir']}/{config['output']['experiment_name']}/weights/best.pt"
        validate_model(best_model, 'data.yaml')
    
    