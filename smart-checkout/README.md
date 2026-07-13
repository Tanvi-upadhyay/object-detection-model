# Smart Checkout System (Docker Guide)

This folder contains the self-checkout tray application powered by YOLOv8 (multi-object localization) + DINOv2 (feature extraction) + FAISS (similarity search database).

---

## 🚀 How to Run with Docker (Recommended)

Running with Docker ensures that all ML packages (PyTorch, FAISS, OpenCV, FastAPI, etc.) are set up correctly inside the container without requiring any installation on your local machine.

### Prerequisites
- Install **[Docker Desktop](https://www.docker.com/products/docker-desktop/)** (Windows/macOS/Linux).

### Steps to Run
1. Open a terminal/PowerShell in the repository root directory (`object-detection`).
2. Run the following command to build the image and launch the container:
   ```bash
   docker compose -f smart-checkout/docker-compose.yml up --build -d
   ```
3. Once the build is complete (it will pre-download the DINOv2 model and cache it inside the container image), open your web browser and go to:
   **[http://localhost:8000](http://localhost:8000)**
4. Allow webcam permissions when prompted by your browser, choose your camera (integrated camera, DroidCam, etc.), and start scanning!

### How to Stop the Container
To stop the application, run:
```bash
docker compose -f smart-checkout/docker-compose.yml down
```

---

## 🛠️ Configuration Details

- **Port Mapping:** The container runs on port `8000` (mapped to `localhost:8000`).
- **Resource Constraints:** The application is constrained to **2 CPU cores** and **1.5 GB RAM** inside `docker-compose.yml` to prevent it from hogging server memory on resource-limited laptops.
- **Webcam Security Context:** Modern browsers restrict webcam access to "Secure Contexts". Since `localhost` is always considered a secure context, accessing the webcam on `http://localhost:8000` works out of the box without needing an HTTPS setup.
