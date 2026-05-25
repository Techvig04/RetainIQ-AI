# Use a lightweight Python 3.6 image
FROM python:3.6-slim

# Set the working directory in the container
WORKDIR /app

# Install system build tools required for old ML libraries
RUN apt-get update && apt-get install -y gcc g++ libgomp1

# Copy your requirements and install them
COPY requirements.txt requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Copy all your project files into the container
COPY . .

# Expose port 5000 for Flask
EXPOSE 5000

# Command to run the application
CMD ["python", "app.py"]