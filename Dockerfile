# 1. Start with a lightweight version of Python 3.9
FROM python:3.9-slim

# 2. Set the working directory inside the container
WORKDIR /app

# 3. Copy our list of library dependencies into the container
COPY requirements.txt .

# 4. Install the required libraries inside the container
RUN pip install --no-cache-dir -r requirements.txt

# 5. Copy the rest of our project files (app.py, model.pkl, etc.) into the container
COPY . .

# 6. Expose port 5000 so the outside world can communicate with the API
EXPOSE 5000

# 7. Tell the container what command to run when it starts
CMD ["python", "app.py"]