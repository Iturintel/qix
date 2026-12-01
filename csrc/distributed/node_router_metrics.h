#pragma once

// The node router's GET /metrics body: every copy's Prometheus text merged into one.
//
// A copy is one tnd.serve process behind the router; its index is its position in --upstreams.
// `merge_copy_metrics` is pure: no I/O, no lock, no clock. The router's handler scrapes the copies
// and hands the texts over.
//
// What the merge does to a copy's text:
//   * A sample with an `engine` label gets that label's value replaced with the copy index. vLLM's
//     data-parallel front end emits one series per engine with engine="<rank>" and does not sum
//     them (vllm/v1/metrics/loggers.py:PrometheusStatLogger, read from main on 2026-11-25).
//   * A sample with no `engine` label gets tnd_copy="<index>" appended.
//   * Each family's # HELP and # TYPE are written once (the first seen), and a family's samples
//     stay together, in copy order.
//   * Other comment lines are dropped. A sample line that does not parse is dropped and counted.
//
// After the copies' families come the router's own:
//   tnd_router_copies_total / _scraped / _dead / _failed   gauges: all, in this body, not asked, no answer
//   tnd_router_copy_scraped{tnd_copy}                      gauge: 1 when that copy is in this body
//   tnd_router_metric_lines_dropped                        gauge: unparsable sample lines, this scrape
//   tnd_node_kv_cache_usage                                gauge: 1 - sum(free) / sum(total) of the raw
//                                                          tnd_kv_blocks_* gauges (a percentage cannot be
//                                                          averaged); written only when every scraped
//                                                          copy reported its blocks, so a figure for
//                                                          part of the node never carries the node's name
//   tnd_node_kv_copies                                     gauge: scraped copies that reported blocks

#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace tnd {
namespace distributed {

// The Content-Type each copy answers /metrics with (csrc/server/prom_render.h:kPromContentType).
inline constexpr char kNodeMetricsContentType[] = "text/plain; version=0.0.4; charset=utf-8";

enum class CopyScrape {
  kScraped, // answered 200; `body` is its text
  kDead,    // marked dead by the health monitor; not asked
  kFailed,  // asked; no 200 within the router's connect and probe timeouts
};

struct CopyMetrics {
  int copy = 0;
  CopyScrape state = CopyScrape::kFailed;
  std::string body;
};

// `merge_copy_metrics(copies)` below returns one body for the node. `copies` holds every copy the
// router fronts, in copy order. The file is header-only, as node_router_fds.h is: the function is
// pure text handling and two translation units use it (node_router.cpp and its test).

namespace node_metrics_detail {

struct Family {
  std::string name, help, type;
  std::string samples; // relabelled lines, in copy order
};

struct Families {
  std::vector<Family> list; // first-seen order
  std::unordered_map<std::string, size_t> index;
  Family &get(std::string_view name) {
    const std::string key(name);
    auto it = index.find(key);
    if (it == index.end()) {
      it = index.emplace(key, list.size()).first;
      list.push_back(Family{key, "", "", ""});
    }
    return list[it->second];
  }
};

inline bool is_space(char c) { return c == ' ' || c == '\t'; }

inline std::string_view first_token(std::string_view &s) {
  size_t i = 0;
  while (i < s.size() && is_space(s[i]))
    ++i;
  size_t j = i;
  while (j < s.size() && !is_space(s[j]))
    ++j;
  const std::string_view tok = s.substr(i, j - i);
  while (j < s.size() && is_space(s[j]))
    ++j;
  s.remove_prefix(j);
  return tok;
}

// True when `name` is `family` or `family` plus a suffix the exposition format gives a family's
// samples (histogram and summary parts, and prometheus_client's counter suffixes).
inline bool in_family(std::string_view name, std::string_view family) {
  if (family.empty() || name.size() < family.size() || name.substr(0, family.size()) != family)
    return false;
  const std::string_view rest = name.substr(family.size());
  return rest.empty() || rest == "_bucket" || rest == "_sum" || rest == "_count" ||
         rest == "_total" || rest == "_created";
}

// One sample line, split. `labels` is the text between the braces (empty when there are none).
struct Sample {
  std::string_view name, labels, rest; // rest: the value and an optional timestamp
};

// Splits `line`; false when it has no name, an unclosed brace or quote, or no value.
inline bool split_sample(std::string_view line, Sample &out) {
  size_t i = 0;
  while (i < line.size() && line[i] != '{' && !is_space(line[i]))
    ++i;
  if (i == 0)
    return false;
  out.name = line.substr(0, i);
  out.labels = {};
  if (i < line.size() && line[i] == '{') {
    const size_t start = ++i;
    bool quoted = false;
    for (; i < line.size(); ++i) {
      const char c = line[i];
      if (quoted) {
        if (c == '\\')
          ++i; // the escaped character is part of the value
        else if (c == '"')
          quoted = false;
      } else if (c == '"') {
        quoted = true;
      } else if (c == '}') {
        break;
      }
    }
    if (i >= line.size())
      return false;
    out.labels = line.substr(start, i - start);
    ++i;
  }
  while (i < line.size() && is_space(line[i]))
    ++i;
  out.rest = line.substr(i);
  return !out.rest.empty();
}

// The label text with engine="<copy>" in place of any `engine` label, or with tnd_copy="<copy>"
// appended when there is none. False when the label text does not parse.
inline bool relabel(std::string_view labels, const std::string &copy, std::string &out) {
  out.clear();
  bool has_engine = false;
  size_t i = 0;
  while (i < labels.size()) {
    while (i < labels.size() && (is_space(labels[i]) || labels[i] == ','))
      ++i;
    if (i >= labels.size())
      break;
    const size_t name_start = i;
    while (i < labels.size() && labels[i] != '=')
      ++i;
    if (i >= labels.size())
      return false;
    size_t name_end = i;
    while (name_end > name_start && is_space(labels[name_end - 1]))
      --name_end;
    const std::string_view name = labels.substr(name_start, name_end - name_start);
    ++i; // '='
    while (i < labels.size() && is_space(labels[i]))
      ++i;
    if (name.empty() || i >= labels.size() || labels[i] != '"')
      return false;
    const size_t value_start = i++;
    for (; i < labels.size() && labels[i] != '"'; ++i)
      if (labels[i] == '\\')
        ++i;
    if (i >= labels.size())
      return false;
    ++i; // closing quote
    if (!out.empty())
      out += ',';
    out.append(name);
    out += '=';
    if (name == "engine") {
      has_engine = true;
      out += '"' + copy + '"';
    } else {
      out.append(labels.substr(value_start, i - value_start));
    }
  }
  if (!has_engine) {
    if (!out.empty())
      out += ',';
    out += "tnd_copy=\"" + copy + "\"";
  }
  return true;
}

inline void gauge(std::string &o, const char *name, const char *help, const std::string &value) {
  o += "# HELP ";
  o += name;
  o += ' ';
  o += help;
  o += "\n# TYPE ";
  o += name;
  o += " gauge\n";
  o += name;
  o += ' ' + value + '\n';
}

} // namespace node_metrics_detail

inline std::string merge_copy_metrics(const std::vector<CopyMetrics> &copies) {
  using namespace node_metrics_detail;
  Families fams;
  size_t scraped = 0, dead = 0, failed = 0, dropped = 0;
  double kv_total = 0.0, kv_free = 0.0;
  size_t kv_copies = 0;
  std::string labels;

  for (const CopyMetrics &c : copies) {
    if (c.state == CopyScrape::kDead) {
      ++dead;
      continue;
    }
    if (c.state == CopyScrape::kFailed) {
      ++failed;
      continue;
    }
    ++scraped;
    const std::string copy = std::to_string(c.copy);
    std::string current; // the family the body opened last
    double total = -1.0, free_blocks = -1.0;
    std::string_view body(c.body);
    while (!body.empty()) {
      const size_t nl = body.find('\n');
      std::string_view line = body.substr(0, nl);
      body.remove_prefix(nl == std::string_view::npos ? body.size() : nl + 1);
      if (!line.empty() && line.back() == '\r')
        line.remove_suffix(1);
      while (!line.empty() && is_space(line.front()))
        line.remove_prefix(1);
      if (line.empty())
        continue;
      if (line.front() == '#') {
        std::string_view rest = line.substr(1);
        const std::string_view kind = first_token(rest);
        if (kind != "HELP" && kind != "TYPE")
          continue; // any other comment
        const std::string_view name = first_token(rest);
        if (name.empty())
          continue;
        Family &f = fams.get(name);
        current = f.name;
        std::string &slot = kind == "HELP" ? f.help : f.type;
        if (slot.empty())
          slot.assign(rest);
        continue;
      }
      Sample s;
      if (!split_sample(line, s) || !relabel(s.labels, copy, labels)) {
        ++dropped;
        continue;
      }
      Family &f = fams.get(in_family(s.name, current) ? std::string_view(current) : s.name);
      f.samples.append(s.name);
      f.samples += '{' + labels + "} ";
      f.samples.append(s.rest);
      f.samples += '\n';
      if (s.name == "tnd_kv_blocks_total" || s.name == "tnd_kv_blocks_free") {
        const std::string value(s.rest.substr(0, s.rest.find_first_of(" \t")));
        char *end = nullptr;
        const double v = std::strtod(value.c_str(), &end);
        if (end != value.c_str() && v >= 0.0)
          (s.name == "tnd_kv_blocks_total" ? total : free_blocks) = v;
      }
    }
    // A copy counts toward the node's usage only with both gauges and free <= total (a torn read
    // with free above total reads 0 in the copy's own vllm:kv_cache_usage_perc; here it is left out).
    if (total >= 0.0 && free_blocks >= 0.0 && free_blocks <= total) {
      kv_total += total;
      kv_free += free_blocks;
      ++kv_copies;
    }
  }

  std::string o;
  size_t bytes = 1024;
  for (const Family &f : fams.list)
    bytes += f.samples.size() + f.help.size() + 2 * f.name.size() + 32;
  o.reserve(bytes + 256 * copies.size());
  for (const Family &f : fams.list) {
    if (f.samples.empty())
      continue;
    if (!f.help.empty())
      o += "# HELP " + f.name + ' ' + f.help + '\n';
    if (!f.type.empty())
      o += "# TYPE " + f.name + ' ' + f.type + '\n';
    o += f.samples;
  }

  gauge(o, "tnd_router_copies_total", "Copies of the server behind this node router.",
        std::to_string(copies.size()));
  gauge(o, "tnd_router_copies_scraped", "Copies whose /metrics answered and are in this body.",
        std::to_string(scraped));
  gauge(o, "tnd_router_copies_dead", "Copies marked dead by the health monitor and not asked.",
        std::to_string(dead));
  gauge(o, "tnd_router_copies_failed",
        "Copies asked for /metrics that did not answer 200 within the router's timeouts.",
        std::to_string(failed));
  o += "# HELP tnd_router_copy_scraped 1 when that copy's series are in this body, else 0.\n"
       "# TYPE tnd_router_copy_scraped gauge\n";
  for (const CopyMetrics &c : copies)
    o += "tnd_router_copy_scraped{tnd_copy=\"" + std::to_string(c.copy) + "\"} " +
         (c.state == CopyScrape::kScraped ? "1\n" : "0\n");
  gauge(o, "tnd_router_metric_lines_dropped",
        "Sample lines of this scrape the router could not parse and left out.",
        std::to_string(dropped));
  // A usage over fewer copies than this body holds is one part of the node under the node's
  // name: a copy at 90 % beside an unreported copy at 10 % would read 0.9. So the line is
  // written only when every scraped copy reported both block gauges. tnd_node_kv_copies is
  // always written; tnd_node_kv_copies < tnd_router_copies_scraped says why the line is absent.
  if (kv_copies > 0 && kv_copies == scraped && kv_total > 0.0) {
    char b[40];
    std::snprintf(b, sizeof b, "%.15g", 1.0 - kv_free / kv_total);
    gauge(o, "tnd_node_kv_cache_usage",
          "KV-cache usage of the scraped copies: 1 - sum(tnd_kv_blocks_free) / "
          "sum(tnd_kv_blocks_total). Absent unless tnd_node_kv_copies equals "
          "tnd_router_copies_scraped. 1 means 100 percent usage.",
          b);
  }
  gauge(o, "tnd_node_kv_copies", "Scraped copies that reported both tnd_kv_blocks_* gauges.",
        std::to_string(kv_copies));
  return o;
}

} // namespace distributed
} // namespace tnd
