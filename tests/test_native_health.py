"""Native transport cadence and bounded degraded-input recovery."""
from unittest import TestCase
from unittest.mock import Mock, patch
from PIL import Image

from wordscaper.device.native_transport import VideoReader, NativeConnectionLost
from wordscaper.device.native_ios import NativeIOS


class NativeHealthTests(TestCase):
    def test_publish_tracks_recent_cadence_and_resets_when_stream_invalidates(self):
        reader=VideoReader(8765,720)
        with patch("wordscaper.device.native_transport.time.monotonic",side_effect=[1.0,1.05,1.10,1.15,1.30,1.45,1.60]):
            for _ in range(7):
                reader.publish(Image.new("RGB",(100,200)))
        self.assertAlmostEqual(reader.image.info["native_frame_interval"],.10)
        self.assertEqual(reader.image.info["native_published_at"],1.60)
        self.assertEqual(reader.frame_id,7)
        reader.clear_image()
        self.assertFalse(reader.publish_intervals)
        self.assertIsNone(reader.last_publish)

    def test_slow_video_adds_stationary_contacts_without_changing_path(self):
        points=[(10,20),(30,40),(50,60)]
        device=NativeIOS(None,None,None,("start","move","end"))
        device.send=Mock()
        frame=Image.new("RGB",(100,200))
        frame.info["native_frame_interval"]=.15
        with patch("wordscaper.device.native_ios.time.sleep") as delay:
            device.swipe_points(frame,points,fast=True)
        events=device.send.call_args_list
        self.assertEqual(events[0].args,((.1,.1),"start"))
        self.assertEqual(events[-1].args,((.5,.3),"end"))
        self.assertEqual(sum(c.args[1]=="end" for c in events),1)
        self.assertGreaterEqual(sum(c.args==((.3,.2),"move") for c in events),2)
        self.assertIn(.15,[c.args[0] for c in delay.call_args_list])
        self.assertGreater(sum(c.args[0] for c in delay.call_args_list),1.4)

    def test_stale_frame_requires_new_frame_or_reconnect(self):
        old=Image.new("RGB",(100,200))
        old.info.update(native_frame_id=10,native_published_at=1.0)
        new=old.copy();new.info.update(native_frame_id=11,native_published_at=5.0)
        reader=Mock()
        reader.capture.side_effect=[old,new]
        device=NativeIOS(reader,None,None,("start","move","end"))
        with patch("wordscaper.device.native_transport.time.monotonic",return_value=5.0):
            self.assertIs(device.capture(),new)
        reader.capture.assert_called_with(timeout=3,after_id=10)
        reader.capture.side_effect=[old,TimeoutError()]
        with patch("wordscaper.device.native_transport.time.monotonic",return_value=5.0):
            with self.assertRaises(NativeConnectionLost):
                device.capture()
