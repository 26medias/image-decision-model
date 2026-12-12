import unittest
from unittest.mock import Mock, patch

from camera import monitor

JPEG = b"\xff\xd8\x00\x11\xff\xd9"


def fake_link(header, image=JPEG):
    link = Mock()
    link.read_until.side_effect = [header, b"ERROR no packet\r\n"]
    link.read.return_value = image
    return link


class MonitorTest(unittest.TestCase):
    @patch("camera.monitor.serial.Serial")
    def test_connect_waits_for_boot_before_sending_pixels(self, serial):
        link = serial.return_value
        link.read_until.return_value = b"boot\nIDM ready"
        monitor.connect("COM-test")
        link.read_until.assert_called_once_with(b"IDM ready", 4096)
        link.write.assert_not_called()

    def test_current_frame(self):
        link = fake_link(b"IDM1 8 6 3.1 2.8 13900 Face\n")
        meta, frame = monitor.request(link)
        self.assertEqual(frame, JPEG)
        self.assertEqual(meta["label"], "Face")
        self.assertEqual(meta["seq"], 8)

    def test_legacy_frame_has_no_prediction(self):
        link = fake_link(b"<<JPEG 6>>\r\n")
        meta, frame = monitor.request(link)
        self.assertEqual(frame, JPEG)
        self.assertEqual(meta, {"source": "s3cam-test"})
        link.write.assert_called_once_with(b"c")

    def test_bad_legacy_frames(self):
        for header, data in [
            (b"<<JPEG 6000000>>\r\n", JPEG),
            (b"<<JPEG 6>>\r\n", JPEG[:-1]),
        ]:
            with self.assertRaises(ValueError):
                monitor.request(fake_link(header, data))

    @patch("camera.monitor.connect")
    def test_timeout_switches_protocol_then_keeps_working_link(self, connect):
        silent = Mock()
        silent.read_until.side_effect = TimeoutError()
        old = fake_link(b"<<JPEG 6>>\r\n")
        old.read_until.side_effect = [b"<<JPEG 6>>\r\n"] * 2
        connect.side_effect = [silent, old]
        camera = monitor.Camera("COM-test")
        with self.assertRaises(TimeoutError):
            camera.capture()
        for seq in [1, 2]:
            self.assertEqual(camera.capture()[0]["seq"], seq)
        self.assertEqual(connect.call_count, 2)
        connect.assert_called_with("COM-test", 921600)
