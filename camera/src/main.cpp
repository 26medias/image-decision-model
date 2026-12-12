#include <Arduino.h>
#include <esp_camera.h>
#include <img_converters.h>
#include "decision.h"

extern const uint8_t modelStart[] asm("_binary_base_idm_start");
extern const uint8_t modelEnd[] asm("_binary_base_idm_end");
static uint8_t gray[4096], *rgb;
static bool cameraReady;
static uint32_t seq;

static bool setupCamera() {
    // ESP32-S3-EYE mapping from Electronics/s3cam-test.
    camera_config_t c = {};
    c.ledc_channel = LEDC_CHANNEL_0;
    c.ledc_timer = LEDC_TIMER_0;
    c.pin_d0=11; c.pin_d1=9; c.pin_d2=8; c.pin_d3=10;
    c.pin_d4=12; c.pin_d5=18; c.pin_d6=17; c.pin_d7=16;
    c.pin_xclk=15; c.pin_pclk=13; c.pin_vsync=6; c.pin_href=7;
    c.pin_sccb_sda=4; c.pin_sccb_scl=5;
    c.pin_pwdn=-1; c.pin_reset=-1;
    c.xclk_freq_hz=20000000;
    c.pixel_format=PIXFORMAT_JPEG;
    c.frame_size=FRAMESIZE_QVGA;
    c.jpeg_quality=18;
    c.fb_count=2;
    c.fb_location=CAMERA_FB_IN_PSRAM;
    c.grab_mode=CAMERA_GRAB_LATEST;
    rgb = (uint8_t*)ps_malloc(320*240*3);
    if (!rgb) return false;
    esp_err_t err=esp_camera_init(&c);
    if (err!=ESP_OK) Serial.printf("ERROR camera 0x%x\n",err);
    return err==ESP_OK;
}

// Area average over 5 x 3.75 pixels. Vertical units are quarter-pixels.
// fmt2rgb888 emits BGR triples for JPEG in the Arduino ESP32 camera driver.
static void downsample() {
    for (int y=0; y<64; ++y) {
        int top=y*15, end=top+15;
        for (int x=0; x<64; ++x) {
            int sum=0;
            for (int row=top/4; row*4<end; ++row) {
                int overlap=min(end, row*4+4)-max(top,row*4);
                const uint8_t *p=rgb+(row*320+x*5)*3;
                for (int i=0; i<5; ++i,p+=3)
                    sum += overlap*(29*p[0]+150*p[1]+77*p[2]);
            }
            gray[y*64+x]=(sum+9600)/19200;
        }
    }
}

static void run(bool test) {
    camera_fb_t *fb=nullptr;
    if (test) {
        if (Serial.readBytes((char*)gray,4096)!=4096) {
            Serial.println("ERROR short input");
            return;
        }
    } else {
        if (!cameraReady || !(fb=esp_camera_fb_get())) {
            Serial.println("ERROR camera offline");
            return;
        }
        if (fb->width!=320 || fb->height!=240 ||
            !fmt2rgb888(fb->buf,fb->len,fb->format,rgb)) {
            esp_camera_fb_return(fb);
            Serial.println("ERROR decode");
            return;
        }
        downsample();
    }
    uint32_t start=micros();
    float logit=idm::predict(gray);
    uint32_t elapsed=micros()-start;
    Serial.printf("IDM1 %u %u %.6f %.6f %u %s\n",++seq,fb?(unsigned)fb->len:0,
                  logit,idm::threshold,elapsed,logit>idm::threshold?"Face":"None");
    if (fb) {
        Serial.write(fb->buf,fb->len);
        esp_camera_fb_return(fb);
    }
}

void setup() {
    Serial.setRxBufferSize(8192);
    Serial.begin(115200);
    delay(200);
    if (!idm::init(modelStart, modelEnd-modelStart)) {
        Serial.println("ERROR invalid model");
        while(true) delay(1000);
    }
    cameraReady=setupCamera();
    Serial.printf("IDM ready psram=%u camera=%d sensor=%x\n",ESP.getPsramSize(),
                  cameraReady,cameraReady?esp_camera_sensor_get()->id.PID:0);
}

void loop() {
    int cmd=Serial.read();
    if (cmd=='c') run(false);
    else if (cmd=='t') run(true);
    else delay(1);
}
