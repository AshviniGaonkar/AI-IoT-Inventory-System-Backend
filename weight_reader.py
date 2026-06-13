"""
Weight Reader — OCR-based digital scale display reading
Uses EasyOCR to read digits from the camera frame.
Auto-detects the bright LCD/LED display region — no manual ROI needed.

Usage:
    from weight_reader import WeightReader
    reader = WeightReader()
    weight_kg = reader.read(frame)   # auto-finds display & reads digits
"""

import re
import cv2
import numpy as np

try:
    import easyocr
except ImportError:
    easyocr = None


class WeightReader:
    """Reads weight from a digital scale display visible in the camera frame."""

    def __init__(self, roi=None):
        """
        Parameters
        ----------
        roi : tuple (x1, y1, x2, y2) or None
            Pixel coordinates of the scale display region.
            If None, auto-detection is used every frame.
        """
        if easyocr is None:
            raise ImportError(
                "easyocr is required: pip install easyocr"
            )
        self.roi = roi
        self._reader = easyocr.Reader(['en'], gpu=True, verbose=False)
        self._last_weight = None
        self._last_auto_roi = None  # last auto-detected ROI for overlay
        self._reading_window = []   # sliding window for majority vote
        self._window_size = 18

    # ------------------------------------------------------------------
    # ROI helpers
    # ------------------------------------------------------------------
    def set_roi(self, x1, y1, x2, y2):
        """Set the region of interest manually."""
        self.roi = (x1, y1, x2, y2)

    @staticmethod
    def select_roi_interactive(frame):
        """Let the user draw a rectangle on the frame to select the ROI.
        Returns (x1, y1, x2, y2) or None if cancelled."""
        print("[WeightReader] Draw a rectangle around the scale display, then press ENTER.")
        r = cv2.selectROI("Select Scale Display", frame, fromCenter=False, showCrosshair=True)
        cv2.destroyWindow("Select Scale Display")
        if r[2] == 0 or r[3] == 0:
            return None
        x1, y1, w, h = r
        return (x1, y1, x1 + w, y1 + h)

    # ------------------------------------------------------------------
    # Auto-detect the scale display region
    # ------------------------------------------------------------------
    @staticmethod
    def detect_display(frame):
        """Find the dark LCD display rectangle in the frame.

        The SF-400A scale has a dark LCD window (dark background, light digits)
        embedded in a tan/beige case. We look for dark rectangles with the
        right aspect ratio and size.
        Returns (x1, y1, x2, y2) or None.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Threshold for DARK regions (the LCD screen itself is dark)
        _, dark = cv2.threshold(gray, 80, 255, cv2.THRESH_BINARY_INV)

        # Clean up noise
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (10, 5))
        dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, kernel, iterations=2)
        dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, kernel, iterations=1)

        contours, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        frame_h, frame_w = frame.shape[:2]
        frame_area = frame_h * frame_w
        best = None
        best_score = 0

        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            area = w * h
            aspect = w / h if h > 0 else 0

            # Filter: LCD display is a wide dark rectangle
            # - Between 0.2% and 15% of frame area
            # - Wider than tall (aspect ratio 1.5 to 5)
            # - Minimum 40x20 pixels
            if area < frame_area * 0.002:
                continue
            if area > frame_area * 0.15:
                continue
            if w < 40 or h < 20:
                continue
            if aspect < 1.5 or aspect > 5.0:
                continue

            # Score: prefer larger, more filled rectangles
            rect_fill = cv2.contourArea(cnt) / area if area > 0 else 0
            score = area * rect_fill

            if score > best_score:
                best_score = score
                pad_x, pad_y = int(w * 0.05), int(h * 0.05)
                best = (
                    max(0, x - pad_x),
                    max(0, y - pad_y),
                    min(frame_w, x + w + pad_x),
                    min(frame_h, y + h + pad_y),
                )

        return best

    # ------------------------------------------------------------------
    # Image preprocessing for OCR
    # ------------------------------------------------------------------
    @staticmethod
    def preprocess(crop):
        """Preprocess a cropped scale-display image for better OCR accuracy.

        The SF-400A has a dark LCD background with lighter gray 7-segment digits.
        Simple 4x upscale gives the best results — CLAHE and thresholding
        both hurt accuracy on this display type.
        """
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        return cv2.resize(gray, (w * 4, h * 4), interpolation=cv2.INTER_CUBIC)

    # ------------------------------------------------------------------
    # Core reading
    # ------------------------------------------------------------------
    @staticmethod
    def _parse_weight(text):
        """Extract a numeric weight value (grams, no decimals) from OCR text."""
        text = text.replace('O', '0').replace('o', '0')
        text = text.replace('l', '1').replace('I', '1')
        text = text.replace(',', '').replace('.', '').replace(' ', '')

        match = re.search(r'(\d+)', text)
        if match:
            try:
                return int(match.group(1))
            except ValueError:
                return None
        return None

    def read(self, frame):
        """Read the weight from the current frame.

        If no ROI is set, auto-detects the display region first.

        Returns
        -------
        float or None
            Weight value (assumed kg), or None if unreadable.
        """
        # Determine ROI: use fixed ROI if set, otherwise auto-detect
        if self.roi is not None:
            roi = self.roi
        else:
            roi = self.detect_display(frame)
            self._last_auto_roi = roi

        if roi is None:
            return self._last_weight

        x1, y1, x2, y2 = roi
        h, w = frame.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)

        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return self._last_weight

        processed = self.preprocess(crop)

        results = self._reader.readtext(
            processed,
            allowlist='0123456789',
            detail=1,
            paragraph=False,
        )

        # Pick the highest-confidence result with 2+ digits
        # Single digits are almost always noise from surrounding text
        best_val = None
        best_conf = 0.0
        for bbox, txt, conf in results:
            digits = ''.join(c for c in txt if c.isdigit())
            if len(digits) < 2:
                continue
            val = self._parse_weight(digits)
            print(f"[OCR DEBUG] text='{txt}' digits='{digits}' val={val} conf={conf:.3f}")
            if val is not None and 0 < val < 10000 and conf > best_conf:
                best_conf = conf
                best_val = val

        if best_val is not None and best_conf > 0.4:
            # Add to sliding window
            self._reading_window.append(best_val)
            if len(self._reading_window) > self._window_size:
                self._reading_window.pop(0)

            # Majority vote: pick the most common value in the window
            majority = max(set(self._reading_window), key=self._reading_window.count)
            self._last_weight = majority
            self._last_auto_roi = roi
            return majority

        return self._last_weight

    def get_active_roi(self):
        """Return the currently active ROI (fixed or last auto-detected)."""
        return self.roi if self.roi is not None else self._last_auto_roi

    def draw_overlay(self, frame, weight, item_name=None):
        """Draw the ROI rectangle and weight text on the frame."""
        active_roi = self.get_active_roi()
        if active_roi:
            x1, y1, x2, y2 = active_roi
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
            label = "SCALE (auto)" if self.roi is None else "SCALE"
            cv2.putText(frame, label, (x1, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        if weight is not None:
            wt_label = f"Weight: {weight} g"
            if item_name:
                wt_label = f"{item_name}: {weight} g"
            cv2.putText(frame, wt_label, (12, 88),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        return frame
