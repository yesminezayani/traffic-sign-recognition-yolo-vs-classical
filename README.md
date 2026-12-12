# Comparison Between Deep Learning and Classical Vision

## Objective
The objective is to compare two approaches for traffic sign recognition and speed alert systems.

## Approach 1 – Deep Learning
- YOLOv8s
- Requires model training.
- Uses GPU for training and inference acceleration.
- Detects and classifies traffic signs into 43 classes.

## Approach 2 – Classical Computer Vision
- OpenCV and NumPy.
- No Deep Learning model training.
- Uses color segmentation, shape detection and digit recognition.
- Can run using CPU.

## Comparison Criteria

| Criterion | Deep Learning | Classical Vision |
|---|---|---|
| Detection method | YOLOv8s | HSV and shape detection |
| Training | Required | Not required |
| Hardware | GPU recommended | CPU |
| Recognition | 43 classes | Rule-based recognition |
| Processing speed | To be measured | To be measured |
| Accuracy | To be measured | To be measured |
| Robustness | To be evaluated | To be evaluated |

## Experimental Evaluation

Both approaches must be evaluated using the same test videos and comparable conditions.

The final comparison will include:
- Detection accuracy
- Processing time
- FPS
- Stability of recognition
- False detections
- Hardware requirements

## Conclusion

The final conclusion will be based on the experimental results obtained from both implementations.
