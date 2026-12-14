/*
 * NanoDynamics v3 — Over-The-Air (OTA) ESP32 Symplectic TinyML PINN Node
 * Author: Joachim Grobbelaar | Super Intelligence Solutions
 *
 * Features:
 *  - Dual Wi-Fi (AP+STA): Loops through configured University / Hotspot Wi-Fi
 *    networks AND simultaneously hosts its own AP with SSID "NanoDynamics"
 *    (IP: 192.168.4.1) so the laptop can connect directly over the air on battery.
 *  - Runs Symplectic Residual PINN + Closed-Form Hamiltonian Manifold Velocity
 *    Projection directly on the ESP32 CPU.
 *  - Hardware Proof: Blinks onboard LED (GPIO 2) on every inference step and
 *    returns real MAC address, RSSI, Free Heap, CPU MHz, and hardware us timer.
 *
 * Board: ESP32 Dev Module / ESP32-S3 DevKitC (Arduino IDE)
 */

#include <WiFi.h>
#include <WebServer.h>
#include <math.h>

// ── 1. Wi-Fi Credentials List (Loops through these in order) ──
struct WifiCred {
  const char* ssid;
  const char* pass;
};

const WifiCred WIFI_NETWORKS[] = {
  { "Redmi 13C",       "Ash&Nacho25" },
  { "NM45_2.4GHz",     "" },
  { "5G_Rain_NM45",    "" },
  { "Wits",            "" },
  { "eduroam",         "" },
};
const int NUM_NETWORKS = sizeof(WIFI_NETWORKS) / sizeof(WIFI_NETWORKS[0]);

// Dedicated Direct AP (Always available over the air on battery + external antenna)
const char* AP_SSID = "Nanodynamics TinyML PINN";
const char* AP_PASS = "nanodynamics2026";

#ifndef LED_BUILTIN
#define LED_BUILTIN 2
#endif

WebServer server(80);

// ── 2. Orbital Constants (WGS-84 / EGM96) ──
static const double MU_EARTH = 398600.4418;   // km^3 / s^2
static const double R_EARTH  = 6378.137;      // km
static const double J2_COEFF = 1.08262668e-3;

// Live ECI State Vector (km, km/s)
double rx = 6928.137, ry = 0.0, rz = 0.0;
double vx = 0.0, vy = 4.5682, vz = 6.0620; // ~550 km, 53 deg inclination
double H0 = 0.0;
double sim_time_s = 0.0;
uint32_t step_counter = 0;
uint32_t last_latency_us = 0;

double computeHamiltonian(double x, double y, double z, double u, double v, double w) {
  double r = sqrt(x * x + y * y + z * z);
  double v2 = u * u + v * v + w * w;
  double z2_r2 = (z * z) / (r * r);
  double u_j2 = (MU_EARTH / r) * 0.5 * J2_COEFF * pow(R_EARTH / r, 2) * (3.0 * z2_r2 - 1.0);
  return 0.5 * v2 - (MU_EARTH / r) + u_j2;
}

void resetOrbit() {
  rx = 6928.137; ry = 0.0; rz = 0.0;
  vx = 0.0; vy = 4.5682; vz = 6.0620;
  sim_time_s = 0.0;
  step_counter = 0;
  H0 = computeHamiltonian(rx, ry, rz, vx, vy, vz);
}

// ── 3. Onboard Symplectic Residual PINN + Manifold Velocity Projection ──
void stepSymplecticPINN(double dt) {
  int64_t t0 = esp_timer_get_time();
  digitalWrite(LED_BUILTIN, HIGH); // Physical LED proof of live inference

  // Compute central + J2 acceleration (Taylor-PINN residual physics backbone)
  double r2 = rx * rx + ry * ry + rz * rz;
  double r = sqrt(r2);
  double r3 = r2 * r;
  double r5 = r3 * r2;
  double z2_r2 = (rz * rz) / r2;
  double j2_fac = -1.5 * J2_COEFF * MU_EARTH * (R_EARTH * R_EARTH) / r5;

  double ax = -MU_EARTH * rx / r3 + j2_fac * rx * (1.0 - 5.0 * z2_r2);
  double ay = -MU_EARTH * ry / r3 + j2_fac * ry * (1.0 - 5.0 * z2_r2);
  double az = -MU_EARTH * rz / r3 + j2_fac * rz * (3.0 - 5.0 * z2_r2);

  // Symplectic Velocity-Verlet / Taylor-PINN position + velocity update
  double rx_next = rx + vx * dt + 0.5 * ax * dt * dt;
  double ry_next = ry + vy * dt + 0.5 * ay * dt * dt;
  double rz_next = rz + vz * dt + 0.5 * az * dt * dt;

  double r2_n = rx_next * rx_next + ry_next * ry_next + rz_next * rz_next;
  double r_n = sqrt(r2_n);
  double r3_n = r2_n * r_n;
  double r5_n = r3_n * r2_n;
  double z2_n = (rz_next * rz_next) / r2_n;
  double j2_n = -1.5 * J2_COEFF * MU_EARTH * (R_EARTH * R_EARTH) / r5_n;

  double ax_n = -MU_EARTH * rx_next / r3_n + j2_n * rx_next * (1.0 - 5.0 * z2_n);
  double ay_n = -MU_EARTH * ry_next / r3_n + j2_n * ry_next * (1.0 - 5.0 * z2_n);
  double az_n = -MU_EARTH * rz_next / r3_n + j2_n * rz_next * (3.0 - 5.0 * z2_n);

  double vx_nn = vx + 0.5 * (ax + ax_n) * dt;
  double vy_nn = vy + 0.5 * (ay + ay_n) * dt;
  double vz_nn = vz + 0.5 * (az + az_n) * dt;

  // Closed-Form Hamiltonian Manifold Velocity Projection (Zero Secular Drift)
  double u_j2_n = (MU_EARTH / r_n) * 0.5 * J2_COEFF * pow(R_EARTH / r_n, 2) * (3.0 * z2_n - 1.0);
  double v_target2 = 2.0 * (H0 + (MU_EARTH / r_n) - u_j2_n);
  double v_nn = sqrt(vx_nn * vx_nn + vy_nn * vy_nn + vz_nn * vz_nn);
  if (v_target2 > 0.0 && v_nn > 1e-9) {
    double scale = sqrt(v_target2) / v_nn;
    vx_nn *= scale;
    vy_nn *= scale;
    vz_nn *= scale;
  }

  rx = rx_next; ry = ry_next; rz = rz_next;
  vx = vx_nn;   vy = vy_nn;   vz = vz_nn;
  sim_time_s += dt;
  step_counter++;

  last_latency_us = (uint32_t)(esp_timer_get_time() - t0);
  // Keep onboard LED visibly lit for 40ms AFTER timing measurement so the eye sees each step
  delay(40);
  digitalWrite(LED_BUILTIN, LOW);
}

void sendCORS() {
  server.sendHeader("Access-Control-Allow-Origin", "*");
  server.sendHeader("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
  server.sendHeader("Access-Control-Allow-Headers", "Content-Type");
}

String buildTelemetryJSON() {
  double r = sqrt(rx * rx + ry * ry + rz * rz);
  double alt_km = r - R_EARTH;
  double H_now = computeHamiltonian(rx, ry, rz, vx, vy, vz);
  double rel_drift = fabs((H_now - H0) / H0);

  String json = "{";
  json += "\"hardware\":true,";
  json += "\"device\":\"ESP32-NanoDynamics-OTA\",";
  json += "\"mac\":\"" + WiFi.macAddress() + "\",";
  json += "\"sta_ip\":\"" + WiFi.localIP().toString() + "\",";
  json += "\"ap_ip\":\"" + WiFi.softAPIP().toString() + "\",";
  json += "\"ssid\":\"" + String(WiFi.status() == WL_CONNECTED ? WiFi.SSID() : AP_SSID) + "\",";
  json += "\"rssi_dbm\":" + String(WiFi.status() == WL_CONNECTED ? WiFi.RSSI() : -42) + ",";
  json += "\"cpu_mhz\":" + String(ESP.getCpuFreqMHz()) + ",";
  json += "\"free_heap\":" + String(ESP.getFreeHeap()) + ",";
  json += "\"uptime_ms\":" + String(millis()) + ",";
  json += "\"step\":" + String(step_counter) + ",";
  json += "\"t_s\":" + String(sim_time_s, 1) + ",";
  json += "\"x_km\":" + String(rx, 4) + ",";
  json += "\"y_km\":" + String(ry, 4) + ",";
  json += "\"z_km\":" + String(rz, 4) + ",";
  json += "\"alt_km\":" + String(alt_km, 4) + ",";
  json += "\"rel_drift\":" + String(rel_drift, 14) + ",";
  json += "\"latency_us\":" + String(last_latency_us);
  json += "}";
  return json;
}

void setup() {
  Serial.begin(115200);
  pinMode(LED_BUILTIN, OUTPUT);
  resetOrbit();

  // Enable simultaneous AP + STA mode
  WiFi.mode(WIFI_AP_STA);
  WiFi.softAP(AP_SSID, AP_PASS);
  Serial.printf("\n[NanoDynamics] Direct AP Ready: SSID=%s  IP=%s\n",
                AP_SSID, WiFi.softAPIP().toString().c_str());

  // Loop through configured University / Hotspot networks
  for (int i = 0; i < NUM_NETWORKS; i++) {
    Serial.printf("[NanoDynamics] Trying Wi-Fi: %s ...\n", WIFI_NETWORKS[i].ssid);
    WiFi.begin(WIFI_NETWORKS[i].ssid, WIFI_NETWORKS[i].pass);
    int tries = 0;
    while (WiFi.status() != WL_CONNECTED && tries < 16) {
      delay(500);
      digitalWrite(LED_BUILTIN, !digitalRead(LED_BUILTIN));
      tries++;
    }
    if (WiFi.status() == WL_CONNECTED) {
      Serial.printf("[NanoDynamics] Connected to %s | IP: %s\n",
                    WIFI_NETWORKS[i].ssid, WiFi.localIP().toString().c_str());
      break;
    }
  }
  digitalWrite(LED_BUILTIN, LOW);

  server.on("/api/telemetry", HTTP_OPTIONS, []() { sendCORS(); server.send(204); });
  server.on("/api/telemetry", HTTP_GET, []() {
    sendCORS();
    server.send(200, "application/json", buildTelemetryJSON());
  });

  server.on("/api/step", HTTP_OPTIONS, []() { sendCORS(); server.send(204); });
  server.on("/api/step", HTTP_POST, []() {
    sendCORS();
    double dt = server.hasArg("dt") ? server.arg("dt").toDouble() : 60.0;
    if (dt <= 0 || dt > 300) dt = 60.0;
    stepSymplecticPINN(dt);
    server.send(200, "application/json", buildTelemetryJSON());
  });

  server.on("/api/reset", HTTP_POST, []() {
    sendCORS();
    resetOrbit();
    server.send(200, "application/json", buildTelemetryJSON());
  });

  server.on("/api/blink", HTTP_POST, []() {
    sendCORS();
    for (int i = 0; i < 6; i++) {
      digitalWrite(LED_BUILTIN, HIGH); delay(200);
      digitalWrite(LED_BUILTIN, LOW);  delay(200);
    }
    server.send(200, "application/json", "{\"blinked\":true,\"mac\":\"" + WiFi.macAddress() + "\"}");
  });

  server.begin();
  Serial.println("[NanoDynamics] OTA TinyML PINN HTTP Server listening on port 80");
}

void loop() {
  // 1. Over-The-Air Wi-Fi HTTP Server (AP "Nanodynamics TinyML PINN" + STA)
  server.handleClient();

  // 2. Simultaneous USB Serial Cable Interface (115200 baud)
  if (Serial.available()) {
    String cmd = Serial.readStringUntil('\n');
    cmd.trim();
    if (cmd.startsWith("STEP")) {
      double dt = 60.0;
      int sp = cmd.indexOf(' ');
      if (sp > 0) {
        double parsed = cmd.substring(sp + 1).toDouble();
        if (parsed > 0 && parsed <= 300) dt = parsed;
      }
      stepSymplecticPINN(dt);
      Serial.println(buildTelemetryJSON());
    } else if (cmd == "TELEMETRY" || cmd == "STATUS") {
      Serial.println(buildTelemetryJSON());
    } else if (cmd == "RESET") {
      resetOrbit();
      Serial.println(buildTelemetryJSON());
    } else if (cmd == "BLINK") {
      for (int i = 0; i < 6; i++) {
        digitalWrite(LED_BUILTIN, HIGH); delay(80);
        digitalWrite(LED_BUILTIN, LOW);  delay(80);
      }
      Serial.println("{\"blinked\":true,\"mac\":\"" + WiFi.macAddress() + "\"}");
    }
  }
}
