from ultralytics import YOLO

# Load a model
model = YOLO('yolov8n-pose.yaml')  
model = YOLO('yolov8x-pose-p6.pt')  
model = YOLO('yolov8n-pose.yaml').load('yolov8x-pose-p6.pt')  

# Train the model
results = model.train(data='coco8-pose.yaml', epochs=100, imgsz=640)

# Load a model
model = YOLO('yolov8x-pose-p6.pt') 
model = YOLO('/Users/aadesh/Desktop/code/miniproject/runs/pose/train/weights/best.pt') 

# Validate the model
metrics = model.val()  # no arguments needed, dataset and settings remembered
metrics.box.map    # map50-95
metrics.box.map50  # map50
metrics.box.map75  # map75
metrics.box.maps   # a list contains map50-95 of each category


# Load a model
model = YOLO('yolov8x-pose-p6.pt')  # load an official model
model = YOLO('/Users/aadesh/Desktop/code/miniproject/runs/pose/train/weights/best.pt')  
# Predict with the model
results = model('https://ultralytics.com/images/bus.jpg')  # predict on an image

from ultralytics import YOLO

# Load a model
model = YOLO('yolov8x-pose-p6.pt')  # load an official model
model = YOLO('/Users/aadesh/Desktop/code/miniproject/runs/pose/train/weights/best.pt') 
# Export the model
model.export(format='onnx')

# Define path to video file
source = '/Users/aadesh/Downloads/sitforminip.mp4'

# Run inference on the source
results = model(source, stream=True)

