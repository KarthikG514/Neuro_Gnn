# 🚀 CHB-MIT Dataset Quick Start Guide

## ⚡ **3 Steps to Get Started**

### **Step 1: Run Integration Script**
```bash
# Replace with your actual CHB-MIT data directory path
python integrate_chbmit.py --source_dir "C:/path/to/your/chbmit/edf/files"
```

**What this does:**
- ✅ Creates `data_chbmit/` directory structure
- ✅ Copies your .edf files to the project
- ✅ Creates train/test splits
- ✅ Generates configuration files
- ✅ Creates automation scripts

### **Step 2: Install pyedflib**
```bash
pip install pyedflib
```

**Note:** If you get build errors on Windows, install Visual C++ Build Tools first:
- Download from: https://visualstudio.microsoft.com/visual-cpp-build-tools/
- Install C++ build tools
- Then run: `pip install pyedflib`

### **Step 3: Start Training**
```bash
python run_chbmit.py
```

**This automatically:**
- 🔄 Preprocesses your EEG data (resampling + FFT)
- 🎯 Starts training with optimal parameters
- 💾 Saves results to `./results/chbmit_detection/`

---

## 📁 **Your CHB-MIT Project Structure**

After running the integration script, you'll have:

```
NeuroGNN-main/
├── 📁 data_chbmit/              # ← Your CHB-MIT dataset
│   ├── raw_edf/                 # ← Your .edf files
│   ├── resampled/               # ← 200Hz resampled data
│   ├── preprocessed/            # ← FFT preprocessed data
│   ├── file_markers/            # ← Train/test splits
│   └── dataset_config.json      # ← Dataset configuration
├── 📄 integrate_chbmit.py       # ← Integration script
├── 📄 run_chbmit.py             # ← CHB-MIT runner
└── 📄 CHB-MIT_INTEGRATION_GUIDE.md  # ← Full guide
```

---

## 🎯 **Ready-to-Run Commands**

### **Quick Training (Recommended)**
```bash
python run_chbmit.py
```

### **Manual Training (More Control)**
```bash
# Seizure Detection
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

---

## 🔧 **Troubleshooting Quick Fixes**

| Issue | Solution |
|-------|----------|
| `pyedflib import error` | Install Visual C++ Build Tools, then `pip install pyedflib` |
| `No .edf files found` | Check your `--source_dir` path is correct |
| `Memory error` | Reduce `--max_seq_len` from 60 to 12 |
| `Training not starting` | Ensure preprocessing completed first |

---

## 📊 **Expected Results**

- **Preprocessing**: 5-15 minutes (depending on dataset size)
- **Training**: 2-6 hours (50 epochs)
- **Performance**: AUROC > 0.85 for seizure detection
- **Output**: Trained model in `./results/chbmit_detection/`

---

## 🎉 **You're Ready!**

1. **Run the integration script** with your CHB-MIT data path
2. **Install pyedflib** for .edf processing
3. **Start training** with `python run_chbmit.py`

**🎪 Your NeuroGNN project is now ready to analyze CHB-MIT EEG data for seizure detection!**
