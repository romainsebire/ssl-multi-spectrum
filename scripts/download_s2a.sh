#!/bin/bash
# Download and extract Sentinel-2A unlabeled dataset (~124 GB)

set -e

mkdir -p data
cd data

echo "Downloading S2A dataset parts..."

wget -c -O s2a.tar.gz.partaa "https://www.dropbox.com/scl/fo/0ca5g354y1tn8cw7dwk85/AITOGzyxyqCoKJjhzXbuOH4/s2a.tar.gz.partaa?rlkey=h8yirspxk6r312634qabi412m&e=1&st=x90erzjv&dl=1"
wget -c -O s2a.tar.gz.partab "https://www.dropbox.com/scl/fo/0ca5g354y1tn8cw7dwk85/AN5iLpgIOwJ6TWNhqAzuDcw/s2a.tar.gz.partab?rlkey=h8yirspxk6r312634qabi412m&e=1&st=v6m8n9w7&dl=1"
wget -c -O s2a.tar.gz.partac "https://www.dropbox.com/scl/fo/0ca5g354y1tn8cw7dwk85/AJutAYqAJ8hQ69aIL4RXZyQ/s2a.tar.gz.partac?rlkey=h8yirspxk6r312634qabi412m&e=1&st=ed7eqamq&dl=1"
wget -c -O s2a.tar.gz.partad "https://www.dropbox.com/scl/fo/0ca5g354y1tn8cw7dwk85/AP0sa-5mR8mzBoYBN10sa9w/s2a.tar.gz.partad?rlkey=h8yirspxk6r312634qabi412m&e=1&st=p0bii2m4&dl=1"
wget -c -O s2a.tar.gz.partae "https://www.dropbox.com/scl/fo/0ca5g354y1tn8cw7dwk85/AG3d3HP7pOgePdY4ni2yJ9s/s2a.tar.gz.partae?rlkey=h8yirspxk6r312634qabi412m&e=1&st=odnubqp0&dl=1"

echo "Merging parts..."
cat s2a.tar.gz.part* > s2a_full.tar.gz

echo "Extracting..."
tar -xvf s2a_full.tar.gz

echo "Cleaning up..."
rm s2a.tar.gz.part*
rm s2a_full.tar.gz

echo "Done. S2A data extracted to data/s2a/"
