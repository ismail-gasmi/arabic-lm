# Running Arabic LM Training on Google Colab

Follow these steps to run Phase B training with a free NVIDIA T4 GPU on Colab:

1. **Open Colab:** Go to [colab.research.google.com](https://colab.research.google.com).
2. **Upload Notebook:** Click `File` → `Upload Notebook` and select [`notebooks/colab_train.ipynb`](file:///home/smello/ezmo/notebooks/colab_train.ipynb).
3. **Enable GPU:** Go to `Runtime` → `Change runtime type` → select **T4 GPU** → click `Save`.
4. **Connect Repository:** In the first code cell, run:
   ```bash
   !git clone https://github.com/smelloo/ezmo.git
   %cd ezmo
   !pip install -r requirements.txt
   ```
5. **Run Training Arm:** Execute the desired training cell, for example:
   ```bash
   !python projects/arabic-lm/src/train.py --arm rp_pooled --device cuda --max-words 20000000 --batch-size 64
   ```
6. **Mount Google Drive (Optional for Checkpoints):**
   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   ```
7. **Evaluate / Download Results:** Commit or copy output logs in `projects/arabic-lm/results/` back to the repository.
