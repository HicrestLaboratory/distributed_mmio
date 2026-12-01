// Converts dynamic matrices between .mtxd (text) and .bmtxd (binary).
// The original events are kept as they are (no combining), with their order
// and the header comments. Each event is checked while reading.

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include <mmio/io.h>
#include <dynamic/dio.h>

using namespace mmio::dynamic::io;

static long file_size(const std::string& name) {
  FILE* f = fopen(name.c_str(), "rb");
  if (!f) return -1;
  fseek(f, 0, SEEK_END);
  long s = ftell(f);
  fclose(f);
  return s;
}

int main(int argc, char** argv) {
  if (argc < 2) {
    printf("Usage: %s <file.mtxd|file.bmtxd> [-d|--double-val]\n", argv[0]);
    printf("  .mtxd  -> .bmtxd (values on 4 bytes, or 8 with -d)\n");
    printf("  .bmtxd -> .mtxd\n");
    return EXIT_FAILURE;
  }
  std::string in = argv[1];
  bool double_val = false;
  for (int i = 2; i < argc; i++) {
    std::string flag = argv[i];
    if (flag == "-d" || flag == "--double-val") double_val = true;
    else { fprintf(stderr, "Unknown option: %s\n", argv[i]); return EXIT_FAILURE; }
  }

  bool to_binary = is_mtxd(in);
  if (!to_binary && !is_bmtxd(in)) fail(fail_local, "%s: the input must be a .mtxd or .bmtxd file", in.c_str());

  FILE* f = fopen(in.c_str(), to_binary ? "r" : "rb");
  if (!f) fail(fail_local, "cannot open %s", in.c_str());
  Header h = read_header(f, !to_binary, fail_local);
  std::vector<RawEvent<uint64_t, double>> events;
  read_events<uint64_t, double>(f, h, 0, h.nevents, events, fail_local);
  fclose(f);

  Header out = h;
  out.binary = to_binary;
  if (to_binary) {
    out.idx_bytes = (uint8_t)mmio::io::required_bytes(std::max(h.nrows, h.ncols));
    out.val_bytes = h.pattern ? 0 : (double_val ? 8 : 4);
    if (h.integer && out.val_bytes == 4) {
      // Integers must be stored exactly
      for (const auto& e : events)
        if ((double)(float)e.val != e.val)
          fail(fail_local, "event %llu: integer value %.0f cannot be stored exactly on 4 bytes, use -d",
               (unsigned long long)e.pos + 1, e.val);
    }
  } else {
    out.idx_bytes = out.val_bytes = 0;
  }

  std::string out_name = in.substr(0, in.find_last_of('.')) + (to_binary ? ".bmtxd" : ".mtxd");
  FILE* g = fopen(out_name.c_str(), to_binary ? "wb" : "w");
  if (!g) fail(fail_local, "cannot write %s", out_name.c_str());
  write_header(g, out);
  write_events(g, out, events);
  if (fclose(g) != 0) fail(fail_local, "error while writing %s", out_name.c_str());

  long si = file_size(in), so = file_size(out_name);
  printf("%s -> %s (%llu events)\n", in.c_str(), out_name.c_str(), (unsigned long long)h.nevents);
  printf("Size: %.3f MB -> %.3f MB (%.1f%%)\n", si / 1e6, so / 1e6, si > 0 ? 100.0 * so / si : 0.0);
  return 0;
}
