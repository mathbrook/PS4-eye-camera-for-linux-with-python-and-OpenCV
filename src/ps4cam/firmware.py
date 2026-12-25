"""Upload the OV580 firmware so the camera shows up as a UVC device."""

from importlib.resources import files

import usb.core

VENDOR = 0x05A9
PRODUCT_BOOT = 0x0580  # uninitialised, waiting for firmware
PRODUCT_V1 = 0x058A
PRODUCT_V2 = 0x058B
CHUNK = 512


def upload() -> None:
    for product, version in ((PRODUCT_V1, 1), (PRODUCT_V2, 2)):
        if usb.core.find(idVendor=VENDOR, idProduct=product) is not None:
            print(f"PS4 camera version {version} already initialised")
            return

    dev = usb.core.find(idVendor=VENDOR, idProduct=PRODUCT_BOOT)
    if dev is None:
        raise SystemExit("PS4 camera not found on USB (expected 05a9:0580)")

    dev.set_configuration()
    firmware = files("ps4cam").joinpath("data/firmware_V2.bin").read_bytes()

    # The bootloader takes 512-byte control transfers; the address is split
    # across wValue (low 16 bits) and wIndex (high bits, starting at 0x14).
    index, value = 0x14, 0
    for start in range(0, len(firmware), CHUNK):
        chunk = firmware[start : start + CHUNK]
        sent = dev.ctrl_transfer(0x40, 0x0, value, index, chunk)
        if sent != len(chunk):
            print(f"sent {sent}/{len(chunk)} bytes")
        value += CHUNK
        if value >= 0x10000:
            value, index = 0, index + 1

    # This makes the device reboot into the new firmware, so the transfer
    # itself always fails as the device drops off the bus.
    try:
        dev.ctrl_transfer(0x40, 0x0, 0x2200, 0x8018, [0x5B])
    except usb.core.USBError:
        pass
    print("PS4 camera firmware uploaded and device reset")
