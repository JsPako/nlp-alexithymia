### Transformer API Requirements

These are the versions I used during development and deployment to record the demonstration for the 6G6Z0019_2425_1
Assignment, and different versions may work. However, I can only guarantee it for the following:

- Python : `3.13.2`
  - Pandas : `2.2.3`
  - Numpy : `2.2.4`
  - Seaborn : `0.13.2`
  - Matplotlib : `3.10.1`
  - Transformers : `4.50.3`
  - Tqdm : `4.67.1`
  - Pyarrow : `19.0.1`
  - Fastparquet : `2024.11.0`
  - Scikit-learn : `1.6.1`
  - Torch : `2.6.0`
  - Torchvision : `0.21.0`
  - Torchaudio : `2.6.0`
  - Fastapi : `0.115.12`
  - Fastapi-cli : `0.0.7`
  - Uvicorn : `0.34.0`

The following Python PIP command is tested and successfully deploys all of the requirements on machines accessible to
me:

`pip install pandas==2.2.3 numpy==2.2.4 seaborn==0.13.2 matplotlib==3.10.1 transformers==4.50.3 pyarrow==19.0.1 fastparquet==2024.11.0 tqdm==4.67.1 scikit-learn==1.6.1 fastapi[standard]==0.115.12 uvicorn==0.34.0 torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu126`