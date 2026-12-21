"""Process a local image or video using a supplied reference gallery."""
import argparse

from face_detection_config import FaceDetectionConfig
from face_detector import FaceDetector


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="face_detect_config.yaml")
    args = parser.parse_args(argv)
    detector = FaceDetector(FaceDetectionConfig(args.config))
    results, _ = detector.run()
    print(f"{len(results)} face crops. Report saved to {detector.last_report_path}")


if __name__ == "__main__":
    main()
