# 🚀 NeuroGNN Quick Start Checklist

## 📋 **Pre-Download Checklist** ✅
- [x] Project dependencies installed
- [x] Project structure verified
- [x] Automation scripts tested
- [x] Directory structure created
- [x] Pretrained models available

## 📥 **Dataset Download Steps** (When you get access email)

### **Step 1: Download TUSZ Dataset**
1. Check your email for TUSZ access approval
2. Follow the download link provided
3. Download TUSZ v1.5.2 dataset
4. Extract to: `./data_downloads/tusz_data/`

### **Step 2: Verify Data Structure**
Your extracted folder should look like:
```
data_downloads/tusz_data/
├── edf/
│   ├── train/          # Training data
│   ├── dev/            # Development/test data
│   └── [other folders]
└── [other files]
```

## 🔄 **Data Preprocessing** (Run these commands)

### **Step 1: Resample Signals to 200Hz**
```bash
python run_neurognn_example.py \
    --task preprocess \
    --data_dir ./data_downloads/tusz_data/ \
    --resampled_dir ./resampled_data/ \
    --preproc_dir ./preprocessed_data/
```

**Expected Output:**
- ✅ Signal resampling completed!
- ✅ Preprocessing completed!

## 🎯 **Start Training** (Choose one task)

### **Option A: Seizure Detection (Recommended to start)**
```bash
python run_neurognn_example.py \
    --task detection \
    --data_dir ./data_downloads/tusz_data/ \
    --resampled_dir ./resampled_data/ \
    --preproc_dir ./preprocessed_data/ \
    --save_dir ./results \
    --seq_len 60 \
    --epochs 50 \
    --use_wandb
```

### **Option B: Seizure Classification**
```bash
python run_neurognn_example.py \
    --task classification \
    --data_dir ./data_downloads/tusz_data/ \
    --resampled_dir ./resampled_data/ \
    --preproc_dir ./preprocessed_data/ \
    --save_dir ./results \
    --seq_len 60 \
    --epochs 30
```

### **Option C: Self-Supervised Pre-training**
```bash
python run_neurognn_example.py \
    --task ssl \
    --data_dir ./data_downloads/tusz_data/ \
    --resampled_dir ./resampled_data/ \
    --preproc_dir ./preprocessed_data/ \
    --save_dir ./results \
    --seq_len 60 \
    --epochs 100
```

## 📊 **Monitor Training**

### **Real-time Progress**
- Training logs saved to `./results/[task_name]/`
- Use `--use_wandb` for Weights & Biases tracking
- TensorBoard logs automatically generated

### **Expected Training Time**
- **Detection**: ~2-4 hours (50 epochs)
- **Classification**: ~1-2 hours (30 epochs)  
- **SSL Pre-training**: ~4-8 hours (100 epochs)

## 🔧 **Troubleshooting Quick Fixes**

### **If you get pyedflib errors:**
```bash
# Install Visual C++ Build Tools first, then:
pip install pyedflib
```

### **If you get CUDA out of memory:**
- Reduce `--seq_len` from 60 to 12
- Reduce batch size in the training scripts

### **If data paths are wrong:**
- Double-check the `--data_dir` path
- Ensure TUSZ data is in the expected structure

## 🎉 **Success Indicators**

### **During Preprocessing:**
- ✅ Signal resampling completed!
- ✅ Preprocessing completed!

### **During Training:**
- Model starts training with epoch progress
- Loss values decreasing over time
- Metrics improving (AUROC for detection, F1 for classification)

### **Final Results:**
- Checkpoint saved to `./results/[task_name]/`
- Training logs and metrics available
- Model ready for inference!

## 📞 **Need Help?**

1. **Check the logs** in `./results/[task_name]/`
2. **Review the setup guide**: `NEUROGNN_SETUP_GUIDE.md`
3. **Check the paper**: https://arxiv.org/abs/2405.09568
4. **Examine model code**: `./model/model.py`

---

**🎯 You're all set! Just download the TUSZ dataset and run the commands above.**
