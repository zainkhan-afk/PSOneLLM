# Wrapper around CMake + PSn00bSDK.
#
#   make           configure (first time only) and build; CD image goes to image/
#   make clean     delete build/ and image/
#   make rebuild   clean + build
#
# SDK location defaults to ~/psn00bsdk. Override with:
#   make PSN00BSDK_PREFIX=/opt/psn00bsdk

ifeq ($(strip $(PSN00BSDK_LIBS)),)
PSN00BSDK_PREFIX ?= $(HOME)/psn00bsdk
export PSN00BSDK_LIBS := $(PSN00BSDK_PREFIX)/lib/libpsn00b
export PATH := $(PSN00BSDK_PREFIX)/bin:$(PATH)
endif

PROJECT   := psonellm
BUILD_DIR := build
IMAGE_DIR := image

.PHONY: all clean rebuild

all: $(BUILD_DIR)/build.ninja
	cmake --build $(BUILD_DIR)
	@echo "==> $(CURDIR)/$(IMAGE_DIR)/$(PROJECT).cue"

$(BUILD_DIR)/build.ninja:
	cmake --preset default

clean:
	rm -rf $(BUILD_DIR) $(IMAGE_DIR)

rebuild: clean all
