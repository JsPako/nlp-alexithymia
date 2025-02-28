# Synoptic

apt-get update && \
apt-get upgrade -y && \
apt-get install -y zip unzip nano && \
pip install pandas seaborn transformers

curl -X POST 'https://filebin.net/BIN/Complete' \
     -H 'accept: application/zip' \
     -H 'Content-Type: application/octet-stream' \
     --upload-file Complete.zip -#
