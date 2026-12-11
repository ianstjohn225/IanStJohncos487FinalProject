#!/usr/bin/env bash

echo "Current GPU memory usage:"
nvidia-smi

echo
echo "GPU processes belonging to $USER:"

for pid in $(nvidia-smi \
    --query-compute-apps=pid \
    --format=csv,noheader,nounits | sort -u); do

    owner=$(ps -o user= -p "$pid" | xargs)

    if [[ "$owner" == "$USER" ]]; then
        ps -p "$pid" -o pid,user,etime,args
    fi
done

echo
read -r -p "Enter a PID to terminate (or press Enter to exit): " pid

if [[ -z "$pid" ]]; then
    exit 0
fi

if [[ ! "$pid" =~ ^[0-9]+$ ]]; then
    echo "Invalid PID."
    exit 1
fi

owner=$(ps -o user= -p "$pid" | xargs)

if [[ "$owner" != "$USER" ]]; then
    echo "Error: Process does not belong to you."
    exit 1
fi

ps -p "$pid" -o pid,user,etime,args
read -r -p "Terminate this process? [y/N]: " confirm

if [[ "$confirm" != "y" ]]; then
    exit 0
fi

kill -TERM "$pid" || exit 1
sleep 3

echo
echo "Updated GPU memory usage:"
nvidia-smi