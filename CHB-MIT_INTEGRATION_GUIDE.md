# 🧠 CHB-MIT EEG Dataset Integration Guide

## 📋 **Overview**

The **CHB-MIT Scalp EEG Database** is a collection of EEG recordings from pediatric subjects with intractable seizures. This guide shows you how to integrate it with your NeuroGNN project for seizure detection and classification.

### **Dataset Characteristics:**
- **Format**: European Data Format (.edf)
- **Channels**: 23 EEG channels
- **Sampling Rate**: 256 Hz (will be resampled to 200 Hz)
- **Subjects**: 24 pediatric subjects (chb01-chb24)
- **Content**: Continuous EEG recordings with seizure annotations

---

## 🚀 **Quick Integration Steps**

### **Step 1: Run the Integration Script**
```bash
# Replace with your actual CHB-MIT data directory
python integrate_chbmit.py --source_dir "C:/path/to/your/chbmit/edf/files"
```

### **Step 2: Install pyedflib (if not already installed)**
```bash
pip install pyedflib
```

### **Step 3: Start Training**
```bash
python run_chbmit.py
```

---

## 📁 **Integration Process Details**

### **What the Integration Script Does:**

1. **📁 Creates Directory Structure:**
   ```
   data_chbmit/
   ├── raw_edf/          # Your original .edf files
   ├── resampled/        # 200Hz resampled data
   ├── preprocessed/     # FFT preprocessed data
   ├── file_markers/     # Train/test splits
   └── dataset_config.json
   ```

2. **📋 Copies .edf Files:**
   - Scans your source directory for .edf files
   - Copies them to `data_chbmit/raw_edf/`
   - Maintains original file structure

3. **🎯 Creates File Markers:**
   - **Detection**: Binary seizure vs. non-seizure classification
   - **Classification**: 4-class seizure type classification
   - **SSL**: Self-supervised learning splits

4. **⚙️ Generates Configuration:**
   - Dataset metadata
   - Channel information
   - Sampling rate details

---

## 🎯 **Training with CHB-MIT Dataset**

### **Option 1: Use the Automated Runner**
```bash
python run_chbmit.py
```

This script automatically:
- Checks if preprocessing is needed
- Runs preprocessing if required
- Starts training with optimal parameters

### **Option 2: Manual Training Commands**

#### **Seizure Detection (Binary Classification)**
```bash
python train.py \
    --input_dir ./data_chbmit/resampled \
    --raw_data_dir ./data_chbmit/raw_edf \
    --save_dir ./results/chbmit_detection \
    --max_seq_len 60 \
    --do_train \
    --num_epochs 50 \
    --task detection \
    --metric_name auroc \
    --use_fft \
    --lr_init 1e-4 \
    --num_classes 1 \
    --data_augment \
    --model_name neurognn
```

#### **Seizure Classification (4-class)**
```bash
python train.py \
    --input_dir ./data_chbmit/resampled \
    --raw_data_dir ./data_chbmit/raw_edf \
    --save_dir ./results/chbmit_classification \
    --max_seq_len 60 \
    --do_train \
    --num_epochs 30 \
    --task classification \
    --metric_name F1 \
    --use_fft \
    --lr_init 2e-4 \
    --num_classes 4 \
    --data_augment \
    --dropout 0.5 \
    --model_name neurognn
```

#### **Self-Supervised Pre-training**
```bash
python train_ssl.py \
    --input_dir ./data_chbmit/resampled \
    --raw_data_dir ./data_chbmit/raw_edf \
    --save_dir ./results/chbmit_ssl \
    --max_seq_len 60 \
    --output_seq_len 12 \
    --do_train \
    --num_epochs 100 \
    --task "SS pre-training" \
    --metric_name loss \
    --use_fft \
    --lr_init 5e-4 \
    --data_augment \
    --model_name neurognn
```

---

## 🔧 **Customization Options**

### **Adjust File Markers for Better Labels**

The current integration creates simple train/test splits. For better results, you may want to:

1. **Identify Actual Seizure Segments:**
   - CHB-MIT includes seizure onset/offset annotations
   - Create more accurate seizure vs. non-seizure labels
   - Use clinical annotations for seizure type classification

2. **Customize Train/Test Splits:**
   - Keep subjects separate (subject-wise split)
   - Ensure balanced representation across seizure types
   - Consider temporal dependencies

### **Modify Channel Configuration**

CHB-MIT has 23 channels vs. NeuroGNN's default 19. You can:

1. **Select 19 Channels:**
   - Choose the most relevant channels
   - Map to NeuroGNN's expected electrode positions

2. **Adapt the Model:**
   - Modify `constants.py` for 23 channels
   - Update electrode-to-brain-region mappings

---

## 📊 **Expected Results**

### **Performance Metrics:**
- **Detection**: AUROC > 0.85 (typical for CHB-MIT)
- **Classification**: F1-score > 0.70 (varies by seizure type)
- **Training Time**: 2-6 hours depending on dataset size

### **Dataset Size Impact:**
- **Small Dataset** (< 100 files): Use data augmentation, transfer learning
- **Medium Dataset** (100-500 files): Standard training approach
- **Large Dataset** (> 500 files): Full training, hyperparameter tuning

---

## 🔍 **Troubleshooting**

### **Common Issues:**

1. **pyedflib Import Error:**
   ```bash
   # Install Visual C++ Build Tools first, then:
   pip install pyedflib
   ```

2. **Memory Issues:**
   - Reduce `--max_seq_len` from 60 to 12 seconds
   - Reduce batch size in training scripts
   - Use CPU if GPU memory is insufficient

3. **File Path Errors:**
   - Ensure .edf files are accessible
   - Check directory permissions
   - Verify file format (.edf extension)

4. **Training Not Starting:**
   - Ensure preprocessing completed successfully
   - Check file markers are created correctly
   - Verify data directory paths

---

## 📈 **Advanced Usage**

### **Transfer Learning from TUSZ Models:**
```bash
python train.py \
    --input_dir ./data_chbmit/resampled \
    --raw_data_dir ./data_chbmit/raw_edf \
    --save_dir ./results/chbmit_transfer \
    --max_seq_len 60 \
    --do_train \
    --num_epochs 30 \
    --task detection \
    --metric_name auroc \
    --use_fft \
    --lr_init 1e-5 \
    --num_classes 1 \
    --data_augment \
    --model_name neurognn \
    --fine_tune \
    --load_model_path ./neurognn_checkpoints/detection/neurognn_detection_best.pth.tar
```

### **Hyperparameter Tuning:**
- **Learning Rate**: Try 1e-4, 5e-5, 1e-5
- **Sequence Length**: Test 12s, 30s, 60s
- **Batch Size**: Adjust based on memory (16, 32, 64)
- **Dropout**: Vary between 0.3-0.7 for classification

---

## 🎉 **Success Indicators**

### **During Preprocessing:**
- ✅ Signal resampling completed!
- ✅ Preprocessing completed!
- Files appear in `data_chbmit/resampled/` and `data_chbmit/preprocessed/`

### **During Training:**
- Model starts training with epoch progress
- Loss values decreasing over time
- Metrics improving (AUROC for detection, F1 for classification)

### **Final Results:**
- Checkpoint saved to `./results/chbmit_[task]/`
- Training logs and metrics available
- Model ready for inference on CHB-MIT data

---

## 📞 **Support Resources**

1. **CHB-MIT Dataset Paper**: https://ieeexplore.ieee.org/document/1080928
2. **NeuroGNN Paper**: https://arxiv.org/abs/2405.09568
3. **Integration Script**: `integrate_chbmit.py`
4. **Runner Script**: `run_chbmit.py`
5. **Main Training**: `train.py` and `train_ssl.py`

---

## 🎯 **Next Steps After Integration**

1. **Run the integration script** with your CHB-MIT data
2. **Install pyedflib** for .edf file processing
3. **Start with detection task** (easiest to begin with)
4. **Monitor training progress** and adjust parameters
5. **Evaluate results** and iterate on the model

---

**🎪 You're now ready to use CHB-MIT dataset with NeuroGNN for cutting-edge seizure analysis research!**
