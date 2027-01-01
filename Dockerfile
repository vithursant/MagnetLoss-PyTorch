FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

WORKDIR /workspace/MagnetLoss

# Install Python dependencies (torch and torchvision come with the base image)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

CMD ["python", "magnet_loss_test.py", "--mnist"]
