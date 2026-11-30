// student id: 2025200707
// please change the above line to your student id

#include <assert.h>
#include <getopt.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
  int valid;
  uint64_t tag;
  uint64_t lru;
} CacheLine;

static int hits = 0;
static int misses = 0;
static int evictions = 0;
static int verbose = 0;
static uint64_t timestamp = 0;

void printSummary(int h, int m, int e)
{
  printf("hits:%d misses:%d evictions:%d\n", h, m, e);
  FILE *output_fp = fopen(".csim_results", "w");
  assert(output_fp);
  fprintf(output_fp, "%d %d %d\n", h, m, e);
  fclose(output_fp);
}

void printHelp(const char *name)
{
  printf(
      "Usage: %s [-hv] -s <num> -E <num> -b <num> -t <file>\n"
      "Options:\n"
      "  -h         Print this help message.\n"
      "  -v         Optional verbose flag.\n"
      "  -s <num>   Number of set index bits.\n"
      "  -E <num>   Number of lines per set.\n"
      "  -b <num>   Number of block offset bits.\n"
      "  -t <file>  Trace file.\n\n"
      "Examples:\n"
      "  linux>  %s -s 4 -E 1 -b 4 -t traces/yi.trace\n"
      "  linux>  %s -v -s 8 -E 2 -b 4 -t traces/yi.trace\n",
      name, name, name);
}

static void accessCache(CacheLine *cache, int s, int E, int b, uint64_t addr)
{
  uint64_t set_index = (addr >> b) & ((1ULL << s) - 1ULL);
  uint64_t tag = addr >> (s + b);
  CacheLine *set = &cache[set_index * (uint64_t)E];

  int empty_idx = -1;
  int lru_idx = 0;
  uint64_t min_lru = UINT64_MAX;

  for (int i = 0; i < E; ++i) {
    if (set[i].valid) {
      if (set[i].tag == tag) {
        hits++;
        set[i].lru = ++timestamp;
        if (verbose) {
          printf(" hit");
        }
        return;
      }
      if (set[i].lru < min_lru) {
        min_lru = set[i].lru;
        lru_idx = i;
      }
    } else if (empty_idx == -1) {
      empty_idx = i;
    }
  }

  misses++;
  if (verbose) {
    printf(" miss");
  }

  if (empty_idx != -1) {
    set[empty_idx].valid = 1;
    set[empty_idx].tag = tag;
    set[empty_idx].lru = ++timestamp;
  } else {
    evictions++;
    set[lru_idx].tag = tag;
    set[lru_idx].lru = ++timestamp;
    if (verbose) {
      printf(" eviction");
    }
  }
}

int main(int argc, char *argv[])
{
  int s = -1, E = -1, b = -1;
  const char *trace_file = NULL;
  int opt;

  while ((opt = getopt(argc, argv, "hvs:E:b:t:")) != -1) {
    switch (opt) {
      case 'h':
        printHelp(argv[0]);
        return 0;
      case 'v':
        verbose = 1;
        break;
      case 's':
        s = atoi(optarg);
        break;
      case 'E':
        E = atoi(optarg);
        break;
      case 'b':
        b = atoi(optarg);
        break;
      case 't':
        trace_file = optarg;
        break;
      default:
        printHelp(argv[0]);
        return 1;
    }
  }

  if (s < 0 || E <= 0 || b < 0 || trace_file == NULL) {
    printHelp(argv[0]);
    return 1;
  }

  FILE *fp = fopen(trace_file, "r");
  if (!fp) {
    perror("fopen");
    return 1;
  }

  uint64_t S = 1ULL << s;
  CacheLine *cache = calloc(S * (uint64_t)E, sizeof(CacheLine));
  if (!cache) {
    perror("calloc");
    fclose(fp);
    return 1;
  }

  char line[256];
  while (fgets(line, sizeof(line), fp)) {
    char op;
    unsigned long addr;
    int size;
    if (sscanf(line, " %c %lx,%d", &op, &addr, &size) != 3) {
      continue;
    }
    if (op == 'I') {
      continue;
    }

    if (verbose) {
      printf("%c %lx,%d", op, addr, size);
    }

    if (op == 'L' || op == 'S') {
      accessCache(cache, s, E, b, (uint64_t)addr);
    } else if (op == 'M') {
      accessCache(cache, s, E, b, (uint64_t)addr);
      accessCache(cache, s, E, b, (uint64_t)addr);
    }

    if (verbose) {
      printf("\n");
    }
  }

  free(cache);
  fclose(fp);
  printSummary(hits, misses, evictions);
  return 0;
}