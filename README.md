# Synoptic

apt-get update && \
apt-get upgrade -y && \
apt-get install -y zip unzip nano && \
pip install pandas seaborn transformers pyarrow fastparquet scikit-learn

curl -X POST 'https://filebin.net/7olfzlskx1api2lf/Emotion.zip' \
     -H 'accept: application/zip' \
     -H 'Content-Type: application/octet-stream' \
     --upload-file Synoptic.zip -#
