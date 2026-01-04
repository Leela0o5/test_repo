import cv2
import matplotlib.pyplot as plt
from pathlib import Path
from collections import Counter
import yaml

def visualize_samples(img_dir, label_dir, num_samples=6, save_path=None):
    """Visualize random samples with bounding boxes"""
    
    img_files = list(Path(img_dir).glob('*.jpg'))[:num_samples]
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    
    class_names = ['Long Crack', 'Trans Crack', 'Alligator', 'Corruption', 'Pothole']
    colors = [(255,0,0), (0,255,0), (0,0,255), (255,255,0), (255,0,255)]
    
    for idx, img_path in enumerate(img_files):
        # Read image
        img = cv2.imread(str(img_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        
        # Read labels
        label_path = Path(label_dir) / f"{img_path.stem}.txt"
        if label_path.exists():
            with open(label_path, 'r') as f:
                labels = f.readlines()
            
            # Draw boxes
            for label in labels:
                parts = label.strip().split()
                if len(parts) >= 5:
                    cls, x_c, y_c, bw, bh = map(float, parts[:5])
                    cls = int(cls)
                    
                    # Convert to pixel coords
                    x1 = int((x_c - bw/2) * w)
                    y1 = int((y_c - bh/2) * h)
                    x2 = int((x_c + bw/2) * w)
                    y2 = int((y_c + bh/2) * h)
                    
                    cv2.rectangle(img, (x1, y1), (x2, y2), colors[cls], 2)
                    cv2.putText(img, class_names[cls], (x1, y1-5),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.5, colors[cls], 2)
        
        axes[idx].imshow(img)
        axes[idx].axis('off')
        axes[idx].set_title(img_path.name)
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()

def analyze_class_distribution(label_dir):
    """Analyze class distribution in dataset"""
    
    all_labels = []
    label_files = list(Path(label_dir).glob('*.txt'))
    
    for label_file in label_files:
        with open(label_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if parts:
                    cls = int(parts[0])
                    all_labels.append(cls)
    
    class_counts = Counter(all_labels)
    class_names = {
        0: 'Longitudinal Crack',
        1: 'Transverse Crack',
        2: 'Alligator Crack',
        3: 'Other Corruption',
        4: 'Pothole'
    }
    
    print("\n" + "="*50)
    print("CLASS DISTRIBUTION")
    print("="*50)
    total = sum(class_counts.values())
    for cls in sorted(class_counts.keys()):
        count = class_counts[cls]
        percentage = (count / total) * 100
        print(f"{class_names[cls]:20s}: {count:6d} ({percentage:5.2f}%)")
    print(f"{'TOTAL':20s}: {total:6d}")
    print("="*50 + "\n")
    
    return class_counts

def check_dataset_structure(data_root):
    """Verify dataset structure"""
    
    required_dirs = [
        'train/images',
        'train/labels',
        'val/images',
        'val/labels',
        'test/images'
    ]
    
    print("\n" + "="*50)
    print("DATASET STRUCTURE CHECK")
    print("="*50)
    
    all_exist = True
    for dir_path in required_dirs:
        full_path = Path(data_root) / dir_path
        exists = full_path.exists()
        status = "✅" if exists else "❌"
        print(f"{status} {dir_path:20s}: {full_path}")
        
        if exists and 'images' in dir_path:
            num_files = len(list(full_path.glob('*.jpg')))
            print(f"   └─ Contains {num_files} images")
        
        all_exist = all_exist and exists
    
    print("="*50)
    if all_exist:
        print(" All required directories found!")
    else:
        print("Some directories are missing!")
    print()
    
    return all_exist