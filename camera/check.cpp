#include "src/decision.h"
#include <stdio.h>

int main() {
    uint8_t bytes[6977], frame[4096];
    if (fread(bytes, 1, sizeof bytes, stdin)!=sizeof bytes || !idm::init(bytes,sizeof bytes)) return 1;
    while (fread(frame, 1, sizeof frame, stdin)==sizeof frame)
        printf("%.8f\n", idm::predict(frame));
}
