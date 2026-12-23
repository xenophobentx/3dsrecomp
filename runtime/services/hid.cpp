// hid:USER / hid:SPVR: pad, circle pad, touch screen, accelerometer and gyroscope through shared memory.
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstring>
#include <mutex>
#include <thread>
#if defined(__linux__) && !defined(__ANDROID__)
#include <dirent.h>
#include <linux/hidraw.h>
#include <sys/ioctl.h>
#endif
#include <arpa/inet.h>
#include <fcntl.h>
#include <netdb.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
#include "../platform.h"
#include "../service.h"
#include "services.h"

extern std::atomic<int> g_winshot_request;  // (frontend.cpp)
extern std::atomic<u32> g_live_host;         // (frontend.cpp): host inputs for one-screen play (onescreen.h)
void frontend_live_text(const std::string &s);  // (frontend.cpp): typed as on the host's keyboard
void frontend_live_key(const std::string &name);  // (frontend.cpp): a host key press (SDL key name)
void frontend_live_mouse(float dx, float dy);       // (frontend.cpp): captured mouse motion (aiming)
void watch_arm(u32 guest_addr, u32 bytes);  // (watch.cpp)

namespace onescreen {
u32 host_mask(const char *names);
}

namespace kernel {

namespace {
struct HidState {
    std::shared_ptr<SharedMem> shm;
    std::shared_ptr<Event> ev_pad0 = make_event(ONESHOT, "HID pad0");
    std::shared_ptr<Event> ev_pad1 = make_event(ONESHOT, "HID pad1");
    std::shared_ptr<Event> ev_accel = make_event(ONESHOT, "HID accel");
    std::shared_ptr<Event> ev_gyro = make_event(ONESHOT, "HID gyro");
    std::shared_ptr<Event> ev_debug = make_event(ONESHOT, "HID debugpad");
    u32 last_buttons = 0;
    int accel_on = 0, gyro_on = 0;
    u32 tick = 0;
};
HidState hid;
}  // namespace

static void ensure_shm() {
    if (hid.shm) return;
    hid.shm = std::make_shared<SharedMem>();
    hid.shm->name = "HID";
    hid.shm->size = 0x2B0;
    hid.shm->backing = mem::hle_alloc(0x1000);
}

// RECOMP_LIVE=<file>: input for a running test, one command per line appended to the file while the game runs
// ("<buttons> <frames>", buttons as in RECOMP_INPUT: A, B, A+B, CUP, CDOWN+B, T@x/y...; "WAIT <frames>"). Commands
// run one after the other for that many VBlanks, each followed by a few released frames; the log says when each
// starts. A line "DUMP" writes the state of every thread to the log at once, "MEMDUMP <tag>" snapshots guest memory
// (mem_<tag>_<address>.bin, as RECOMP_MEMDUMP), "POKE8 <hex address> <hex value>" writes a byte at once,
// "WATCH <hex address> [<bytes>]" logs every write to that memory from then on (as RECOMP_WATCH), "POKE32 <hex
// address> <hex value>" / "POKEF <hex address> <float>" write a word at once, "MOUSEREL <dx> <dy>" moves
// the captured mouse (aiming), "MEMDUMPNOW <tag>" and "WINSHOTNOW" snapshot memory or the window at once (while a
// queued command holds its input),
// "DRAG <x>/<y> <x1>/<y1> <frames>" touches and moves (bottom-screen pixels), "PAD <host inputs> <frames>" plays host inputs by position (one-screen play: "PAD zl 6", "PAD rs-up 30"),
// "KEY <SDL key name>" presses a host key, "TEXT <text>" types on the game's own keyboard (the profile's keys), "WINSHOT" writes the whole window at the next frame (window_<frame>.ppm, as RECOMP_WINSHOT).
namespace {
struct LiveCmd {
    u32 buttons = 0;
    int cx = 0, cy = 0, tx = -1, ty = -1, frames = 0;
    std::string memdump;  // "MEMDUMP <tag>": guest memory as mem_<tag>_<address>.bin when the command is reached
    u32 host = 0;         // "PAD <inputs> <frames>": host inputs by position (zl, back, dup, rs-up, ...)
    int x1 = -1, y1 = -1;  // "DRAG <x>/<y> <x1>/<y1> <frames> [<move>]": a touch moving from (tx, ty) to here
    int move = 0;          // (in that many frames, then held there; 0: over the whole command)
    u64 start = 0;
};
struct Live {
    FILE *f = nullptr;
    std::string partial;
    std::vector<LiveCmd> queue;
    size_t next = 0;
    u64 until = 0;  // (VBlanks)
    bool gap = false;
    LiveCmd cur;
    bool active = false;
} live;

LiveCmd parse_live(const std::string &line) {
    LiveCmd c;
    if (line.rfind("DRAG ", 0) == 0) {
        int n = 0;
        sscanf(line.c_str() + 5, "%d/%d %d/%d %d %d", &c.tx, &c.ty, &c.x1, &c.y1, &n, &c.move);
        c.frames = n > 0 ? n : 1;
        return c;
    }
    if (line.rfind("PAD ", 0) == 0) {
        char names[128] = {};
        int n = 0;
        sscanf(line.c_str() + 4, "%127s %d", names, &n);
        c.host = onescreen::host_mask(names);
        c.frames = n > 0 ? n : 1;
        return c;
    }
    if (line.rfind("KEY ", 0) == 0) {  // a host key press (Tab, F2, Escape, ...)
        c.memdump = "@key:" + line.substr(4);
        c.frames = 1;
        return c;
    }
    if (line.rfind("TEXT ", 0) == 0) {  // typed on the game's own keyboard, as on the host's
        c.memdump = "@text:" + line.substr(5);
        c.frames = 1;
        return c;
    }
    if (line == "WINSHOT") {  // the whole window at the next frame (window_<frame>.ppm)
        c.memdump = "@window";
        c.frames = 1;
        return c;
    }
    if (line.rfind("MEMDUMP", 0) == 0) {
        c.memdump = line.size() > 8 ? line.substr(8) : "live";
        c.frames = 1;
        return c;
    }
    char names[128] = {};
    int n = 0;
    if (sscanf(line.c_str(), "%127s %d", names, &n) < 1) return c;
    c.frames = n > 0 ? n : 1;
    std::string s = names;
    std::vector<std::string> parts;
    for (size_t p = 0; p <= s.size();) {
        size_t e = s.find('+', p);
        if (e == std::string::npos) e = s.size();
        parts.push_back(s.substr(p, e - p));
        p = e + 1;
    }
    static const std::pair<const char *, u32> btns[] = {
        {"A", 1 << 0}, {"B", 1 << 1}, {"SELECT", 1 << 2}, {"START", 1 << 3}, {"DRIGHT", 1 << 4}, {"DLEFT", 1 << 5},
        {"DUP", 1 << 6}, {"DDOWN", 1 << 7}, {"R", 1 << 8}, {"L", 1 << 9}, {"X", 1 << 10}, {"Y", 1 << 11},
        {"ZL", 1 << 14}, {"ZR", 1 << 15}};
    for (auto &p : parts) {
        for (auto &[name, bit] : btns)
            if (p == name) c.buttons |= bit;
        if (p == "CUP") c.cy = 155;
        if (p == "CDOWN") c.cy = -155;
        if (p == "CLEFT") c.cx = -155;
        if (p == "CRIGHT") c.cx = 155;
        if (p.rfind("T@", 0) == 0) sscanf(p.c_str() + 2, "%d/%d", &c.tx, &c.ty);
    }
    return c;
}

void live_input(u32 &buttons, s16 &cx, s16 &cy, bool &touch, u16 &tx, u16 &ty) {
    static const char *path = getenv("RECOMP_LIVE");
    if (!path) return;
    if (!live.f) live.f = fopen(path, "r");
    if (!live.f) return;
    char buf[512];
    clearerr(live.f);
    while (fgets(buf, sizeof buf, live.f)) {
        live.partial += buf;
        if (live.partial.back() != '\n') break;
        std::string line = live.partial.substr(0, live.partial.size() - 1);
        live.partial.clear();
        if (line == "DUMP") dump_threads();  // right away: the state of every thread in the log
        else if (line.rfind("MEMDUMPNOW ", 0) == 0) dump_memory(("mem_" + line.substr(11)).c_str());  // right away
        else if (line == "WINSHOTNOW") g_winshot_request = 1;  // right away: the window at the next frame
        else if (line.rfind("MOUSEREL ", 0) == 0) {  // right away: mouse motion while aiming (window points)
            float dx = 0, dy = 0;
            if (sscanf(line.c_str() + 9, "%f %f", &dx, &dy) == 2) frontend_live_mouse(dx, dy);
        }
        else if (line.rfind("POKE32 ", 0) == 0 || line.rfind("POKEF ", 0) == 0) {  // right away: a word or a float
            unsigned a = 0;
            char v[64] = {};
            if (sscanf(line.c_str() + line.find(' ') + 1, "%x %63s", &a, v) == 2) {
                u32 w = (u32)strtoul(v, nullptr, 16);
                if (line[4] == 'F') {
                    const float f = strtof(v, nullptr);
                    memcpy(&w, &f, 4);
                }
                w32(a, w);
            }
        }
        else if (line.rfind("WATCH ", 0) == 0) {  // right away: "WATCH <address> [<bytes>]" logs every write (RECOMP_WATCH)
            unsigned a = 0, n = 4;
            if (sscanf(line.c_str() + 6, "%x %u", &a, &n) >= 1) {
                ::watch_arm(a, n);
            }
        }
        else if (line.rfind("POKE8 ", 0) == 0) {  // right away: "POKE8 <address> <value>" writes a byte of guest memory
            unsigned a = 0, v = 0;
            if (sscanf(line.c_str() + 6, "%x %x", &a, &v) == 2) w8(a, (u8)v);
        }
        else if (!line.empty()) live.queue.push_back(parse_live(line));
    }
    if (g_frame >= live.until) {
        if (live.active) {
            live.active = false;
            live.until = g_frame + 4;  // released for a few frames
            return;
        }
        if (live.next >= live.queue.size()) return;
        live.cur = live.queue[live.next++];
        live.until = g_frame + live.cur.frames;
        live.cur.start = g_frame;
        live.active = true;
        LOG("[live] command %zu starts (%d frames)\n", live.next, live.cur.frames);
        if (live.cur.memdump == "@window") {
            g_winshot_request = 1;
        } else if (live.cur.memdump.rfind("@key:", 0) == 0) {
            frontend_live_key(live.cur.memdump.substr(5));
        } else if (live.cur.memdump.rfind("@text:", 0) == 0) {
            frontend_live_text(live.cur.memdump.substr(6));
        } else if (!live.cur.memdump.empty()) {
            dump_memory(("mem_" + live.cur.memdump).c_str());
        }
    }
    g_live_host = live.active ? live.cur.host : 0;
    if (!live.active) return;
    buttons |= live.cur.buttons;
    if (live.cur.cx || live.cur.cy) {
        cx = (s16)live.cur.cx;
        cy = (s16)live.cur.cy;
    }
    if (live.cur.tx >= 0) {
        touch = true;
        tx = (u16)live.cur.tx;
        ty = (u16)live.cur.ty;
        if (live.cur.x1 >= 0) {  // a drag: there linearly, the last frames held at the end
            const int span = live.cur.move > 0 ? live.cur.move : live.cur.frames - 6;
            const float t = std::min(1.0f, (float)(g_frame - live.cur.start) / std::max(1, span));
            tx = (u16)(live.cur.tx + (live.cur.x1 - live.cur.tx) * t);
            ty = (u16)(live.cur.ty + (live.cur.y1 - live.cur.ty) * t);
        }
    }
}
}  // namespace

// Motion: the accelerometer and the gyroscope as the console's own. Off by default (the console lies still, face
// up); two things turn it on, and add up:
//   RECOMP_MOTION=auto|sdl|dsu|deck|off   a real IMU (a list such as "sdl,dsu" works too). The sources, and the
//                                 order "auto" prefers them in when more than one is sending:
//       sdl    the gamepad's own sensors through SDL (the frontend hands them over): any pad SDL knows the sensors
//              of (DualSense, DualShock 4, Switch Pro, Joy-Con, Steam Controller, Steam Deck...), when the game sees
//              the pad itself. Under Steam Input it does not: Steam's virtual gamepad has no sensors.
//       dsu    a DSU ("cemuhook") motion server, the usual way around that: RECOMP_DSU_HOST (default 127.0.0.1),
//              RECOMP_DSU_PORT (26760), RECOMP_DSU_SLOT (0..3, default 0; "any": the first pad that sends)
//       deck   the Steam Deck's own controller reports, read from its hidraw device without writing to it: the Deck
//              with nothing set up ("auto" opens that device only under Steam, which holds it open already: opening
//              it makes the kernel's own driver for the controller step back)
//     The source in use is the first of those that sent something in the last second; the log says which, and when
//     it changes.
//   RECOMP_TILT_STICK=1           the right stick tilts a console held in the hands: left/right rolls it about the
//                                 line of sight (RECOMP_TILT_DEG at the edge, default 90), up/down pitches it
//                                 (RECOMP_TILT_PITCH_DEG, default 45); RECOMP_TILT_HOLD_DEG is how far the console
//                                 is tipped up at rest (default 45), RECOMP_TILT_INVERT_X / _Y = 1 flip an axis
// The 3DS's frame, for both sensors (Citra's hardware tests, src/core/hle/service/hid/hid.cpp and
// src/android/app/src/main/jni/ndk_motion.cpp in Azahar): lying face up on a table, x to the left, y up out of the
// lower screen, z away from the player. The accelerometer reads 512 per g and (0, -512, 0) there, at 104 Hz; the
// gyroscope reads 14.375 per degree/second about those axes (right-handed), at 101 Hz.
// RECOMP_MOTION_DEBUG=1 logs what is reported every few seconds while a game reads the gyroscope.
namespace {
enum MotionSource { SRC_SDL, SRC_DSU, SRC_DECK, SRC_COUNT };  // (in the order "auto" prefers them)
const char *const kSourceName[SRC_COUNT] = {"the gamepad's sensors (SDL)", "the DSU server", "the Steam Deck's controller"};
struct MotionCfg {
    bool src[SRC_COUNT] = {false, false, false};
    bool deck_always = false, stick = false, debug = false;
    double roll = 90, pitch = 45, hold = 45, sx = 1, sy = 1;
    std::string dsu_host = "127.0.0.1", dsu_port = "26760";
    int dsu_slot = 0;  // (-1: any)
    bool imu() const { return src[SRC_SDL] || src[SRC_DSU] || src[SRC_DECK]; }
    bool on() const { return imu() || stick; }
};
const MotionCfg &motion_cfg() {
    static const MotionCfg cfg = [] {
        MotionCfg c;
        auto flag = [](const char *n) { const char *e = getenv(n); return e && *e == '1'; };
        auto num = [](const char *n, double d, double lo, double hi) {
            const char *e = getenv(n);
            const double v = e && *e ? atof(e) : d;
            return v >= lo && v <= hi ? v : d;
        };
        const char *e = getenv("RECOMP_MOTION");
        const std::string m = e ? e : "";
        if (m == "auto" || m == "1") {
            c.src[SRC_SDL] = c.src[SRC_DSU] = c.src[SRC_DECK] = true;
        } else {  // (named sources; "off", "0" and anything else name none)
            c.src[SRC_SDL] = m.find("sdl") != std::string::npos;
            c.src[SRC_DSU] = m.find("dsu") != std::string::npos;
            c.src[SRC_DECK] = c.deck_always = m.find("deck") != std::string::npos;
        }
        if (const char *h = getenv("RECOMP_DSU_HOST"); h && *h) c.dsu_host = h;
        if (const char *p = getenv("RECOMP_DSU_PORT"); p && atoi(p) > 0 && atoi(p) < 65536) c.dsu_port = p;
        if (const char *p = getenv("RECOMP_DSU_SLOT"); p && *p)
            c.dsu_slot = *p >= '0' && *p <= '3' && !p[1] ? *p - '0' : strcmp(p, "any") == 0 ? -1 : 0;
        c.stick = flag("RECOMP_TILT_STICK");
        c.debug = flag("RECOMP_MOTION_DEBUG");
        c.roll = num("RECOMP_TILT_DEG", 90, 1, 720);
        c.pitch = num("RECOMP_TILT_PITCH_DEG", 45, 0, 720);
        c.hold = num("RECOMP_TILT_HOLD_DEG", 45, 0, 90);
        if (flag("RECOMP_TILT_INVERT_X")) c.sx = -1;
        if (flag("RECOMP_TILT_INVERT_Y")) c.sy = -1;
        return c;
    }();
    return cfg;
}

constexpr double kPi = 3.14159265358979323846;
constexpr double kAccelPerG = 512.0, kGyroPerDps = 14.375;
constexpr u64 kTicksPerSecond = 268111856, kAccelHz = 104, kGyroHz = 101;

// What the IMU in use measured since the gyroscope's last sample (any thread)
constexpr u64 kSourceSilentNs = 1000000000;
struct Motion {
    std::mutex m;
    double turned[3] = {0, 0, 0};  // degrees about the 3DS's axes, not reported yet
    float accel[3] = {0, -1, 0};   // g
    u64 accel_ns = 0;              // (real_ns of that reading; 0: none yet)
    u64 heard[SRC_COUNT] = {};     // (real_ns of each source's last reading)
    int active = -1;               // the source in use
    std::atomic<bool> steam{false};
    u64 readings = 0;
} motion;

// A source's reading, in the 3DS's frame: acceleration in g (or none), rotation in degrees/second over that long
// (or none). Only the source in use is listened to: the first, in the order of preference, that is not silent.
void motion_reading(int src, const float *g, const double *dps, double seconds) {
    std::lock_guard<std::mutex> lk(motion.m);
    const u64 now = real_ns();
    motion.heard[src] = now;
    for (int i = 0; i < src; i++)
        if (motion.heard[i] && now - motion.heard[i] < kSourceSilentNs) return;
    if (motion.active != src) {
        const bool silent = motion.active >= 0 && now - motion.heard[motion.active] >= kSourceSilentNs;
        if (motion.active < 0) LOG("hid: motion from %s\n", kSourceName[src]);
        else if (silent) LOG("hid: motion from %s now (%s went silent)\n", kSourceName[src], kSourceName[motion.active]);
        else LOG("hid: motion from %s now (it comes before %s)\n", kSourceName[src], kSourceName[motion.active]);
        motion.active = src;
        for (double &t : motion.turned) t = 0;
    }
    if (g) {
        for (int i = 0; i < 3; i++) motion.accel[i] = g[i];
        motion.accel_ns = now;
    }
    if (dps && seconds > 0) {
        for (int i = 0; i < 3; i++) motion.turned[i] = std::clamp(motion.turned[i] + dps[i] * seconds, -180.0, 180.0);
        motion.readings++;
    }
}

// A DSU client ("cemuhook" protocol 1001, UDP): every second it asks the server for the slot's state and for its
// pad data, which the server then sends as it comes for a few seconds; nothing answers when no server runs, and
// nothing waits for one. Of the pad data only the motion is used: a time stamp in microseconds, acceleration in g
// and rotation in degrees/second, in the DualShock 4's frame as every server gives it. To the 3DS's frame as
// Azahar maps it (src/input_common/udp/client.cpp): acceleration (-x, y, -z), rotation (-pitch, -yaw, roll).
u32 dsu_crc(const u8 *p, size_t n) {
    u32 c = 0xFFFFFFFF;
    for (size_t i = 0; i < n; i++) {
        c ^= p[i];
        for (int k = 0; k < 8; k++) c = (c >> 1) ^ (0xEDB88320 & (0 - (c & 1)));
    }
    return ~c;
}
void dsu_thread() {
    platform::set_thread_name("dsu");
    const MotionCfg &cfg = motion_cfg();
    auto put32 = [](u8 *p, u32 v) { p[0] = (u8)v, p[1] = (u8)(v >> 8), p[2] = (u8)(v >> 16), p[3] = (u8)(v >> 24); };
    auto get32 = [](const u8 *p) { return (u32)(p[0] | p[1] << 8 | p[2] << 16) | (u32)p[3] << 24; };
    auto getf = [](const u8 *p) {
        float f;
        memcpy(&f, p, 4);
        return (double)f;
    };
    const u32 client_id = (u32)real_ns() ^ (u32)getpid() << 16;
    // a request: "DSUC", version 1001, the length after the header, CRC32 of it all (with zero there), our id, type
    auto request = [&](u8 *m, u32 type, const u8 *body, size_t n) {
        memcpy(m, "DSUC", 4);
        m[4] = 0xE9, m[5] = 0x03;
        m[6] = (u8)(n + 4), m[7] = 0;
        put32(m + 8, 0);
        put32(m + 12, client_id);
        put32(m + 16, type);
        memcpy(m + 20, body, n);
        put32(m + 8, dsu_crc(m, 20 + n));
        return 20 + n;
    };
    bool told_address = false, told_server = false;
    for (;;) {
        addrinfo hints{}, *ai = nullptr;
        hints.ai_family = AF_INET;
        hints.ai_socktype = SOCK_DGRAM;
        if (getaddrinfo(cfg.dsu_host.c_str(), cfg.dsu_port.c_str(), &hints, &ai) != 0 || !ai) {
            if (!told_address)
                LOG("hid: motion: no address for the DSU server %s:%s\n", cfg.dsu_host.c_str(), cfg.dsu_port.c_str());
            told_address = true;
            std::this_thread::sleep_for(std::chrono::seconds(5));
            continue;
        }
        const int fd = socket(AF_INET, SOCK_DGRAM, 0);
        if (fd < 0) {
            freeaddrinfo(ai);
            std::this_thread::sleep_for(std::chrono::seconds(5));
            continue;
        }
        fcntl(fd, F_SETFD, FD_CLOEXEC);
        fcntl(fd, F_SETFL, fcntl(fd, F_GETFL) | O_NONBLOCK);
        u64 asked = 0, got_ns = 0, stamp = 0, win_ns = 0, win_stamp = 0;
        u32 counter = 0;
        int slot = -1;  // (the slot listened to; with "any", the first that sends)
        bool have = false, trust_stamps = true;
        for (;;) {
            const u64 now = real_ns();
            if (!asked || now - asked >= 1000000000ull) {
                asked = now;
                u8 m[32];
                const u8 ports[8] = {1, 0, 0, 0, (u8)std::max(cfg.dsu_slot, 0), 0, 0, 0};  // (one port: that one)
                const u8 pad[8] = {(u8)(cfg.dsu_slot < 0 ? 0 : 1), (u8)std::max(cfg.dsu_slot, 0), 0, 0, 0, 0, 0, 0};
                size_t n = request(m, 0x100001, ports, 8);
                bool ok = sendto(fd, m, n, 0, ai->ai_addr, ai->ai_addrlen) >= 0 || errno == ECONNREFUSED || errno == EAGAIN;
                n = request(m, 0x100002, pad, 8);  // (by slot, or every pad)
                ok = (sendto(fd, m, n, 0, ai->ai_addr, ai->ai_addrlen) >= 0 || errno == ECONNREFUSED || errno == EAGAIN) && ok;
                if (!ok) break;  // (the network changed: start over)
            }
            pollfd p{fd, POLLIN, 0};
            if (poll(&p, 1, 250) <= 0) continue;
            for (;;) {
                u8 r[256];
                const ssize_t n = recv(fd, r, sizeof r, 0);
                if (n <= 0) break;  // (nothing more)
                if (n < 100 || memcmp(r, "DSUS", 4) != 0 || get32(r + 16) != 0x100002) continue;
                const u32 crc = get32(r + 8);
                put32(r + 8, 0);
                if (dsu_crc(r, (size_t)n) != crc) continue;
                if (r[21] != 2) continue;  // (no pad in that slot)
                const u64 t = real_ns();
                if (have && t - got_ns > kSourceSilentNs) have = false, slot = -1;  // (after a silence: afresh)
                if (cfg.dsu_slot >= 0 ? r[20] != cfg.dsu_slot : slot >= 0 && r[20] != slot) continue;
                const u32 c = get32(r + 32);
                if (have && (s32)(c - counter) <= 0) continue;  // (late, or twice)
                const u64 ts = get32(r + 68) | (u64)get32(r + 72) << 32;
                // how long the reading stands for: by the server's clock, unless that does not run like ours
                double seconds = 0;
                if (have) {
                    const double wall = std::min((t - got_ns) / 1e9, 0.05);
                    seconds = trust_stamps && ts > stamp && ts - stamp < 200000 ? (ts - stamp) / 1e6 : wall;
                }
                if (!have || t - win_ns > 2000000000ull) {
                    if (have && trust_stamps && t - win_ns < 4000000000ull) {
                        const double ratio = ((double)ts - (double)win_stamp) / 1e6 / ((t - win_ns) / 1e9);
                        if (ratio < 0.8 || ratio > 1.25) {
                            trust_stamps = false;
                            LOG("hid: motion: the DSU server's time stamps do not run in microseconds, timing its "
                                "packets instead\n");
                        }
                    }
                    win_ns = t;
                    win_stamp = ts;
                }
                if (!told_server) {
                    LOG("hid: motion: DSU server at %s:%s sends slot %d (model %d)\n", cfg.dsu_host.c_str(),
                        cfg.dsu_port.c_str(), r[20], r[22]);
                    told_server = true;
                }
                have = true, got_ns = t, stamp = ts, counter = c, slot = r[20];
                const float g[3] = {(float)-getf(r + 76), (float)getf(r + 80), (float)-getf(r + 84)};
                const double dps[3] = {-getf(r + 88), -getf(r + 92), getf(r + 96)};
                motion_reading(SRC_DSU, g, dps, seconds);
            }
        }
        close(fd);
        freeaddrinfo(ai);
        std::this_thread::sleep_for(std::chrono::seconds(2));
    }
}

#if defined(__linux__) && !defined(__ANDROID__)
// The Steam Deck's controller (28DE:1205): three hidraw devices, one of which sends the 64-byte state report
// (type 9) about 250 times a second with the IMU in it: accelerometer at 16384 per g, gyroscope at 2000 degrees/s
// full scale, in the controller's frame (x right, y away from the player, z up out of the screen). SDL's own
// Steam Deck driver reads the same report (src/joystick/hidapi/SDL_hidapi_steamdeck.c), but Steam hides the device
// from SDL (SDL_GAMECONTROLLER_IGNORE_DEVICES), and that driver takes the trackpads' mouse mode away and leaves the
// IMU as it finds it. Steam switches the IMU off for a layout that binds no gyro: every reading is zero then, and
// only then is anything written to the controller: the one setting that switches the IMU back on (as
// SteamDeckGyroDSU does it).
int deck_open() {
    DIR *d = opendir("/sys/class/hidraw");
    if (!d) return -1;
    int found = -1;
    while (dirent *e = readdir(d)) {
        if (strncmp(e->d_name, "hidraw", 6) != 0) continue;
        char path[300], line[256];
        snprintf(path, sizeof path, "/sys/class/hidraw/%s/device/uevent", e->d_name);
        FILE *f = fopen(path, "r");
        if (!f) continue;
        bool deck = false;
        while (fgets(line, sizeof line, f))
            if (strncmp(line, "HID_ID=", 7) == 0 && strstr(line, ":000028DE:00001205")) deck = true;
        fclose(f);
        if (!deck) continue;
        snprintf(path, sizeof path, "/dev/%s", e->d_name);
        int fd = open(path, O_RDWR | O_NONBLOCK | O_CLOEXEC);
        if (fd < 0) fd = open(path, O_RDONLY | O_NONBLOCK | O_CLOEXEC);
        if (fd < 0) continue;
        pollfd p{fd, POLLIN, 0};
        u8 r[64];
        if (poll(&p, 1, 300) > 0 && read(fd, r, sizeof r) == 64 && r[2] == 9) {  // (the one with the state reports)
            LOG("hid: motion: the Steam Deck's controller is %s\n", path);
            found = fd;
            break;
        }
        close(fd);
    }
    closedir(d);
    return found;
}
void deck_thread() {
    platform::set_thread_name("deck-imu");
    double period = 0.004;  // (seconds per report, measured as it goes)
    for (;;) {
        const int fd = deck_open();
        if (fd < 0) {
            std::this_thread::sleep_for(std::chrono::seconds(3));
            continue;
        }
        u32 last = 0, win_first = 0;
        u64 win_ns = 0;
        bool have = false;
        int zeros = 0;       // (reports in a row with nothing at all from the IMU: it is off)
        u64 switched_ns = 0;
        for (;;) {
            pollfd p{fd, POLLIN, 0};
            const int n = poll(&p, 1, 1000);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0 || (p.revents & (POLLERR | POLLHUP))) break;  // (gone quiet, or gone: look for it again)
            u8 r[64];
            const ssize_t got = read(fd, r, sizeof r);
            if (got < 0 && (errno == EAGAIN || errno == EINTR)) continue;
            if (got <= 0) break;
            if (got != 64 || r[2] != 9) continue;
            auto s16at = [&](int o) { return (double)(s16)(r[o] | r[o + 1] << 8); };
            const u32 seq = r[4] | r[5] << 8 | r[6] << 16 | (u32)r[7] << 24;
            const u32 steps = have ? std::min<u32>(seq - last, 25) : 0;  // (reports missed count as the same motion)
            const u64 t = real_ns();
            if (!have || t - win_ns > 2000000000ull) {  // the report period, from two seconds of reports
                if (have && seq != win_first && t - win_ns < 4000000000ull)
                    period = std::clamp((t - win_ns) / 1e9 / (double)(seq - win_first), 0.002, 0.008);
                win_ns = t;
                win_first = seq;
            }
            last = seq;
            have = true;
            bool off = true;
            for (int o = 24; o < 36; o++) off = off && r[o] == 0;
            zeros = off ? zeros + 1 : 0;
            if (zeros >= 125) {  // half a second (a live one has gravity, and noise): setting 0x30, the IMU's
                                 // mode, to raw acceleration + raw rotation (feature report 0x87)
                if (t - switched_ns > 4000000000ull) {
                    u8 m[65] = {0, 0x87, 3, 0x30, 0x18, 0x00};
                    const bool ok = ioctl(fd, HIDIOCSFEATURE(sizeof m), m) >= 0;
                    if (!switched_ns)
                        LOG("hid: motion: the Steam Deck's IMU is off (Steam does that for a layout with no gyro in "
                            "it); switching it on%s\n", ok ? "" : " failed");
                    switched_ns = t;
                }
                continue;
            }
            // controller -> SDL's gamepad frame (x, z, -y) -> the 3DS's as Azahar maps SDL's sensors
            // (src/input_common/sdl/sdl_impl.cpp: acceleration (x, -y, z), rotation (-x, y, -z))
            const float g[3] = {(float)(s16at(24) / 16384), (float)(-s16at(28) / 16384), (float)(-s16at(26) / 16384)};
            const double k = 2000.0 / 32768;
            const double dps[3] = {-s16at(30) * k, s16at(34) * k, s16at(32) * k};
            motion_reading(SRC_DECK, g, dps, steps * period);
        }
        close(fd);
        std::this_thread::sleep_for(std::chrono::seconds(1));
    }
}
#endif

struct Quat {
    double w, x, y, z;
};
Quat qmul(Quat a, Quat c) {
    return {a.w * c.w - a.x * c.x - a.y * c.y - a.z * c.z, a.w * c.x + a.x * c.w + a.y * c.z - a.z * c.y,
            a.w * c.y - a.x * c.z + a.y * c.w + a.z * c.x, a.w * c.z + a.x * c.y - a.y * c.x + a.z * c.w};
}
Quat qaxis(double x, double y, double z, double deg) {
    const double h = deg * kPi / 360, s = std::sin(h);
    return {std::cos(h), x * s, y * s, z * s};
}
Quat qconj(Quat q) { return {q.w, -q.x, -q.y, -q.z}; }

// The console the right stick holds: tipped up towards the player by the holding angle, rolled about the line of
// sight (z of the table's frame) and pitched about the left-right axis (x) as far as the stick is pushed. Its
// orientation takes the console's frame to the table's; what the sensors read follows from it.
struct StickConsole {
    double roll = 0, pitch = 0;
    Quat q{1, 0, 0, 0};
    bool started = false;
    u64 last = 0;
    // turned: the rotation since the last call, degrees about the console's axes; gravity: as the accelerometer
    // reads it
    void step(const MotionCfg &cfg, s16 sx, s16 sy, u64 now, double turned[3], float gravity[3]) {
        const double dt = last && now > last ? std::min((double)(now - last) / kTicksPerSecond, 0.1) : 0;
        last = now;
        double x = std::clamp(sx / (double)0x7FF, -1.0, 1.0), y = std::clamp(sy / (double)0x7FF, -1.0, 1.0);
        const double n = std::sqrt(x * x + y * y), dead = 0.1;
        const double k = n > dead ? (std::min(n, 1.0) - dead) / (1 - dead) / n : 0;
        // the hands follow the stick quickly, but as hands do: no faster than the gyroscope can tell (it reads up
        // to 2279 degrees/s)
        auto follow = [&](double &v, double target) {
            const double step = (target - v) * (1 - std::exp(-dt / 0.05)), most = 1200 * dt;
            v += std::clamp(step, -most, most);
        };
        follow(roll, cfg.sx * x * k * cfg.roll);
        follow(pitch, cfg.sy * y * k * cfg.pitch);
        const Quat held = qaxis(1, 0, 0, -cfg.hold);
        const Quat now_q = qmul(qmul(qaxis(0, 0, 1, roll), qaxis(1, 0, 0, pitch)), held);
        if (!started) q = now_q, started = true;
        Quat d = qmul(qconj(q), now_q);  // (the step in the console's own frame)
        q = now_q;
        if (d.w < 0) d = {-d.w, -d.x, -d.y, -d.z};
        const double v = std::sqrt(d.x * d.x + d.y * d.y + d.z * d.z);
        const double a = v > 1e-12 ? 2 * std::atan2(v, d.w) / v * 180 / kPi : 0;
        turned[0] = d.x * a, turned[1] = d.y * a, turned[2] = d.z * a;
        const Quat g = qmul(qmul(qconj(q), Quat{0, 0, -1, 0}), q);  // (the table's "down" in the console's frame)
        gravity[0] = (float)g.x, gravity[1] = (float)g.y, gravity[2] = (float)g.z;
    }
};

s16 to_s16(double v) { return (s16)std::clamp<long>(std::lround(v), -32767, 32767); }

// The two sensors' samples at the rates of the real HID module (lock held)
void motion_update(u32 b, u64 now, s16 sx, s16 sy) {
    const MotionCfg &cfg = motion_cfg();
#if defined(__linux__) && !defined(__ANDROID__)
    static bool deck_started;
    if (!deck_started && cfg.src[SRC_DECK] && (cfg.deck_always || motion.steam) && !deterministic()) {
        deck_started = true;
        std::thread(deck_thread).detach();
    }
#endif
    static bool dsu_started;
    if (!dsu_started && cfg.src[SRC_DSU] && !deterministic()) {
        dsu_started = true;
        std::thread(dsu_thread).detach();
    }
    static StickConsole console;
    double turned[3] = {0, 0, 0};
    float gravity[3] = {0, -1, 0};
    if (cfg.stick) console.step(cfg, sx, sy, now, turned, gravity);
    static double sum[3];   // (degrees reported since the gyroscope was enabled, for the debug line)
    static u64 next_accel, next_gyro, next_debug;
    static u64 last_readings;
    {
        std::lock_guard<std::mutex> lk(motion.m);
        const u64 t = real_ns();
        if (motion.active >= 0 && t - motion.heard[motion.active] >= kSourceSilentNs) {
            bool other = false;
            for (u64 h : motion.heard) other = other || (h && t - h < kSourceSilentNs);
            if (!other) {  // (another one's next reading says so itself)
                LOG("hid: motion: %s went silent\n", kSourceName[motion.active]);
                motion.active = -1;
            }
        }
        if (motion.accel_ns && t - motion.accel_ns < 500000000ull)  // (a real IMU's reading, while it comes)
            for (int i = 0; i < 3; i++) gravity[i] = motion.accel[i];
        if (!hid.gyro_on) {  // (nobody integrates: nothing to make up for later)
            for (double &t : motion.turned) t = 0;
            for (double &s : sum) s = 0;
        } else {
            for (int i = 0; i < 3; i++) motion.turned[i] = std::clamp(motion.turned[i] + turned[i], -180.0, 180.0);
        }
    }
    static const bool no_accel = getenv("RECOMP_NO_ACCEL") != nullptr;
    if (hid.accel_on && !no_accel) {
        if (now > next_accel + kTicksPerSecond / 4) next_accel = now;  // (just enabled, or after a pause)
        while (now >= next_accel) {
            next_accel += kTicksPerSecond / kAccelHz;
            const u32 aidx = (r32(b + 0x118) + 1) % 8;
            if (aidx == 0) {
                w64(b + 0x110, r64(b + 0x108));
                w64(b + 0x108, now);
            }
            w32(b + 0x118, aidx);
            const u32 ae = b + 0x128 + aidx * 6;
            const s16 x = to_s16(gravity[0] * kAccelPerG), y = to_s16(gravity[1] * kAccelPerG),
                      z = to_s16(gravity[2] * kAccelPerG);
            w16(ae, (u16)x);
            w16(ae + 2, (u16)y);
            w16(ae + 4, (u16)z);
            w16(b + 0x120, (u16)to_s16(-2 * x));  // the "raw" entry, about twice the value on other axes (Citra's
            w16(b + 0x122, (u16)to_s16(-2 * z));  // hardware tests)
            w16(b + 0x124, (u16)to_s16(2 * y));
            hid.ev_accel->signal();
        }
    }
    if (hid.gyro_on) {
        if (now > next_gyro + kTicksPerSecond / 4) next_gyro = now;
        while (now >= next_gyro) {
            next_gyro += kTicksPerSecond / kGyroHz;
            // the mean rate since the last sample; what does not fit a sample (or its range) goes into the next
            s16 raw[3];
            {
                std::lock_guard<std::mutex> lk(motion.m);
                const double per_degree = kGyroHz * kGyroPerDps;
                for (int i = 0; i < 3; i++) {
                    raw[i] = to_s16(motion.turned[i] * per_degree);
                    motion.turned[i] -= raw[i] / per_degree;
                    sum[i] += raw[i] / per_degree;
                }
            }
            const u32 gidx = (r32(b + 0x168) + 1) % 32;
            if (gidx == 0) {
                w64(b + 0x160, r64(b + 0x158));
                w64(b + 0x158, now);
            }
            w32(b + 0x168, gidx);
            const u32 ge = b + 0x178 + gidx * 6;
            w16(ge, (u16)raw[0]);
            w16(ge + 2, (u16)raw[1]);
            w16(ge + 4, (u16)raw[2]);
            w16(b + 0x170, (u16)raw[0]);  // (the "raw" entry: y and z swapped)
            w16(b + 0x172, (u16)raw[2]);
            w16(b + 0x174, (u16)to_s16(-raw[1]));
            hid.ev_gyro->signal();
        }
        if (cfg.debug && now >= next_debug) {
            next_debug = now + 3 * kTicksPerSecond;
            u64 readings;
            int active;
            {
                std::lock_guard<std::mutex> lk(motion.m);
                readings = motion.readings;
                active = motion.active;
            }
            LOG("hid: motion: gravity %.2f %.2f %.2f g, turned %.1f %.1f %.1f degrees since the gyroscope came on, "
                "%llu readings from %s\n", gravity[0], gravity[1], gravity[2], sum[0], sum[1], sum[2],
                (unsigned long long)(readings - last_readings), active < 0 ? "no IMU" : kSourceName[active]);
            last_readings = readings;
        }
    }
}
}  // namespace

bool hid_motion_sdl() { return motion_cfg().src[SRC_SDL]; }
bool hid_motion_wanted() { return motion_cfg().imu(); }
void hid_motion_steam() { motion.steam = true; }
void hid_motion_gyro(float x, float y, float z, float seconds) {
    const double dps[3] = {x, y, z};
    if (seconds > 0 && seconds < 0.25f) motion_reading(SRC_SDL, nullptr, dps, seconds);
}
void hid_motion_accel(float x, float y, float z) {
    const float g[3] = {x, y, z};
    motion_reading(SRC_SDL, g, nullptr, 0);
}

void hid_update(u32 buttons, s16 cx, s16 cy, bool touch, u16 tx, u16 ty, s16 sx, s16 sy) {
    live_input(buttons, cx, cy, touch, tx, ty);
    Lock lk(kmutex);
    ir_poll(buttons, sx, sy);
    if (!hid.shm) {
        schedule_async();  // (the IR service may have signalled its event)
        return;
    }
    u32 b = hid.shm->backing;
    u64 now = system_tick();
    // circle pad as directional buttons too
    const int th = 41;
    if (cx >= th) buttons |= 1u << 28;
    if (cx <= -th) buttons |= 1u << 29;
    if (cy >= th) buttons |= 1u << 30;
    if (cy <= -th) buttons |= 1u << 31;
    if (touch) buttons |= 1u << 20;
    // pad
    u32 idx = (r32(b + 0x10) + 1) % 8;
    if (idx == 0) {
        w64(b + 0x08, r64(b + 0x00));
        w64(b + 0x00, now);
    }
    w32(b + 0x10, idx);
    w32(b + 0x1C, buttons);
    u32 e = b + 0x28 + idx * 0x10;
    w32(e + 0, buttons);
    w32(e + 4, buttons & ~hid.last_buttons);
    w32(e + 8, hid.last_buttons & ~buttons);
    w16(e + 12, (u16)cx);
    w16(e + 14, (u16)cy);
    hid.last_buttons = buttons;
    // touch
    u32 tidx = (r32(b + 0xB8) + 1) % 8;
    if (tidx == 0) {
        w64(b + 0xB0, r64(b + 0xA8));
        w64(b + 0xA8, now);
    }
    w32(b + 0xB8, tidx);
    u32 te = b + 0xC8 + tidx * 8;
    w16(te, touch ? tx : 0);
    w16(te + 2, touch ? ty : 0);
    w32(te + 4, touch ? 1 : 0);
    w16(b + 0xC0, touch ? tx : 0);
    w16(b + 0xC2, touch ? ty : 0);
    w32(b + 0xC4, touch ? 1 : 0);
    hid.ev_pad0->signal();
    hid.ev_pad1->signal();
    if (motion_cfg().on()) {  // (RECOMP_MOTION, RECOMP_TILT_STICK: the sensors as on the console)
        motion_update(b, now, sx, sy);
        schedule_async();
        return;
    }
    // accelerometer: at rest, face up (y = -1g in the 3DS's frame)
    static const bool no_accel = getenv("RECOMP_NO_ACCEL") != nullptr;
    if (hid.accel_on && !no_accel) {
        u32 aidx = (r32(b + 0x118) + 1) % 8;
        if (aidx == 0) {
            w64(b + 0x110, r64(b + 0x108));
            w64(b + 0x108, now);
        }
        w32(b + 0x118, aidx);
        u32 ae = b + 0x128 + aidx * 6;
        w16(ae, 0);
        w16(ae + 2, (u16)(s16)-512);
        w16(ae + 4, 0);
        hid.ev_accel->signal();
    }
    if (hid.gyro_on) {
        u32 gidx = (r32(b + 0x168) + 1) % 32;
        if (gidx == 0) {
            w64(b + 0x160, r64(b + 0x158));
            w64(b + 0x158, now);
        }
        w32(b + 0x168, gidx);
        u32 ge = b + 0x178 + gidx * 6;
        w16(ge, 0);
        w16(ge + 2, 0);
        w16(ge + 4, 0);
        hid.ev_gyro->signal();
    }
    schedule_async();
}

struct Hid : Service {
    using Service::Service;
    void handle(IPC &ipc) override {
        switch (ipc.cmd()) {
        case 0x000A:  // GetIPCHandles
            ensure_shm();
            ipc.ok(1, 7);
            ipc.set(2, 5u << 26);
            ipc.set(3, add_handle(hid.shm));
            ipc.set(4, add_handle(hid.ev_pad0));
            ipc.set(5, add_handle(hid.ev_pad1));
            ipc.set(6, add_handle(hid.ev_accel));
            ipc.set(7, add_handle(hid.ev_gyro));
            ipc.set(8, add_handle(hid.ev_debug));
            break;
        case 0x0011:
            hid.accel_on++;
            ipc.ok();
            break;
        case 0x0012:
            if (hid.accel_on) hid.accel_on--;
            ipc.ok();
            break;
        case 0x0013:
            hid.gyro_on++;
            ipc.ok();
            break;
        case 0x0014:
            if (hid.gyro_on) hid.gyro_on--;
            ipc.ok();
            break;
        case 0x0015: {  // GetGyroscopeLowRawToDpsCoefficient
            float f = 14.375f;
            ipc.ok(2);
            u32 u;
            memcpy(&u, &f, 4);
            ipc.set(2, u);
            break;
        }
        case 0x0016: {  // GetGyroscopeLowCalibrateParam
            ipc.ok(6);
            const s16 p[9] = {0, 6700, -6700, 0, 6700, -6700, 0, 6700, -6700};
            memcpy(gptr(ipc.buf + 8), p, 18);
            break;
        }
        case 0x0017:  // GetSoundVolume
            ipc.ok(2);
            ipc.set(2, 0x3F);
            break;
        default:
            unimplemented(ipc);
        }
    }
};

void register_hid() {
    register_service(std::make_shared<Hid>("hid:USER"));
    register_service(std::make_shared<Hid>("hid:SPVR"));
}

}  // namespace kernel
