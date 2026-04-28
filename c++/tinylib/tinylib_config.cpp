// Copyright (c) 2025 tinylib
//
// tc_config.cpp - Configuration file reader implementation

#include "tinylib_config.h"
#include "tinylib_common.h"
#include <cassert>
#include <cerrno>
#include <fstream>
#include <sstream>

namespace tinylib {

//////////////////////////////////////////////////////////////////////////////
// ConfigDomain implementation
//////////////////////////////////////////////////////////////////////////////

ConfigDomain::ConfigDomain(const std::string& line) {
  name_ = Common::Trim(line);
}

ConfigDomain::~ConfigDomain() {
  Destroy();
}

ConfigDomain::ConfigDomain(const ConfigDomain& other) {
  *this = other;
}

ConfigDomain& ConfigDomain::operator=(const ConfigDomain& other) {
  if (this != &other) {
    Destroy();

    name_ = other.name_;
    param_ = other.param_;
    key_ = other.key_;
    domain_ = other.domain_;

    const auto& m = other.GetDomainMap();
    for (const auto& pair : m) {
      subdomain_[pair.first] = pair.second->Clone();
    }
  }
  return *this;
}

ConfigDomain::DomainPath ConfigDomain::ParseDomainName(const std::string& path,
                                                       bool with_param) {
  ConfigDomain::DomainPath dp;

  if (with_param) {
    auto pos1 = path.find_first_of(kConfigParamBegin);
    if (pos1 == std::string::npos) {
      throw ConfigException(
          "[Config::ParseDomainName] : param path '" + path + "' is invalid!");
    }

    if (path[0] != kConfigDomainSeparator) {
      throw ConfigException("[Config::ParseDomainName] : param path '" + path +
                            "' must start with '/'!");
    }

    auto pos2 = path.find_first_of(kConfigParamEnd);
    if (pos2 == std::string::npos) {
      throw ConfigException(
          "[Config::ParseDomainName] : param path '" + path + "' is invalid!");
    }

    dp.domains_ = Common::SeparateString<std::string>(
        path.substr(1, pos1 - 1), Common::ToString(kConfigDomainSeparator));
    dp.param_ = path.substr(pos1 + 1, pos2 - pos1 - 1);
  } else {
    if (path[0] != kConfigDomainSeparator) {
      throw ConfigException("[Config::ParseDomainName] : param path '" + path +
                            "' must start with '/'!");
    }

    dp.domains_ = Common::SeparateString<std::string>(
        path.substr(1), Common::ToString(kConfigDomainSeparator));
  }

  return dp;
}

ConfigDomain* ConfigDomain::AddSubDomain(const std::string& name) {
  if (subdomain_.find(name) == subdomain_.end()) {
    domain_.push_back(name);
    subdomain_[name] = new ConfigDomain(name);
  }
  return subdomain_[name];
}

std::string ConfigDomain::GetParamValue(const std::string& name) const {
  auto it = param_.find(name);
  if (it == param_.end()) {
    throw ConfigNoParamException(
        "[ConfigDomain::GetParamValue] param '" + name + "' not exists!");
  }
  return it->second;
}

ConfigDomain* ConfigDomain::GetSubConfigDomain(
    std::vector<std::string>::const_iterator begin,
    std::vector<std::string>::const_iterator end) {
  if (begin == end) {
    return this;
  }

  auto it = subdomain_.find(*begin);
  if (it == subdomain_.end()) {
    return nullptr;
  }

  return it->second->GetSubConfigDomain(begin + 1, end);
}

const ConfigDomain* ConfigDomain::GetSubConfigDomain(
    std::vector<std::string>::const_iterator begin,
    std::vector<std::string>::const_iterator end) const {
  if (begin == end) {
    return this;
  }

  auto it = subdomain_.find(*begin);
  if (it == subdomain_.end()) {
    return nullptr;
  }

  return it->second->GetSubConfigDomain(begin + 1, end);
}

void ConfigDomain::InsertParamValue(
    const std::map<std::string, std::string>& param_map) {
  param_.insert(param_map.begin(), param_map.end());

  for (const auto& pair : param_map) {
    bool found = false;
    for (const auto& key : key_) {
      if (key == pair.first) {
        found = true;
        break;
      }
    }

    if (!found) {
      key_.push_back(pair.first);
    }
  }
}

void ConfigDomain::SetParamValue(const std::string& name,
                                 const std::string& value) {
  param_[name] = value;

  // Remove existing key if present
  for (auto it = key_.begin(); it != key_.end(); ++it) {
    if (*it == name) {
      key_.erase(it);
      break;
    }
  }

  key_.push_back(name);
}

void ConfigDomain::SetParamValue(const std::string& line) {
  if (line.empty()) {
    return;
  }

  for (size_t pos = 0; pos < line.length(); pos++) {
    if (line[pos] == '=') {
      if (pos > 0 && line[pos - 1] == '\\') {
        continue;
      }

      std::string name = Parse(Common::Trim(line.substr(0, pos), " \r\n\t"));

      std::string value;
      if (pos < line.length() - 1) {
        value = Parse(Common::Trim(line.substr(pos + 1), " \r\n\t"));
      }

      SetParamValue(name, value);
      return;
    }
  }

  SetParamValue(line, "");
}

std::string ConfigDomain::Parse(const std::string& s) {
  if (s.empty()) {
    return "";
  }

  std::string param;
  for (size_t pos = 0; pos < s.length(); pos++) {
    char c;
    if (s[pos] == '\\' && pos < s.length() - 1) {
      switch (s[pos + 1]) {
        case '\\':
          c = '\\';
          pos++;
          break;
        case 'r':
          c = '\r';
          pos++;
          break;
        case 'n':
          c = '\n';
          pos++;
          break;
        case 't':
          c = '\t';
          pos++;
          break;
        case '=':
          c = '=';
          pos++;
          break;
        default:
          throw ConfigException(
              "[ConfigDomain::Parse] '" + s + "' is invalid, '" +
              Common::ToString(s[pos]) + Common::ToString(s[pos + 1]) +
              "' couldn't be parsed!");
      }

      param += c;
    } else if (s[pos] == '\\') {
      throw ConfigException("[ConfigDomain::Parse] '" + s + "' is invalid, '" +
                            Common::ToString(s[pos]) + "' couldn't be parsed!");
    } else {
      param += s[pos];
    }
  }

  return param;
}

std::string ConfigDomain::ReverseParse(const std::string& s) {
  if (s.empty()) {
    return "";
  }

  std::string param;
  for (size_t pos = 0; pos < s.length(); pos++) {
    switch (s[pos]) {
      case '\\':
        param += "\\\\";
        break;
      case '\r':
        param += "\\r";
        break;
      case '\n':
        param += "\\n";
        break;
      case '\t':
        param += "\\t";
        break;
      case '=':
        param += "\\=";
        break;
      case '<':
      case '>':
        throw ConfigException("[ConfigDomain::ReverseParse] '" + s +
                              "' is invalid, couldn't be parsed!");
      default:
        param += s[pos];
    }
  }

  return param;
}

std::string ConfigDomain::GetName() const {
  return name_;
}

void ConfigDomain::SetName(const std::string& name) {
  name_ = name;
}

std::vector<std::string> ConfigDomain::GetKey() const {
  return key_;
}

std::vector<std::string> ConfigDomain::GetSubDomain() const {
  return domain_;
}

void ConfigDomain::Destroy() {
  param_.clear();
  key_.clear();
  domain_.clear();

  for (auto& pair : subdomain_) {
    delete pair.second;
  }

  subdomain_.clear();
}

std::string ConfigDomain::ToString(int indent_level) const {
  std::string tab;
  for (int k = 0; k < indent_level; ++k) {
    tab += "\t";
  }

  std::ostringstream buf;

  buf << tab << "<" << ReverseParse(name_) << ">\n";

  for (const auto& key : key_) {
    auto it = param_.find(key);
    assert(it != param_.end());

    if (it->second.empty()) {
      buf << "\t" << tab << ReverseParse(key) << "\n";
    } else {
      buf << "\t" << tab << ReverseParse(key) << "=" << ReverseParse(it->second)
          << "\n";
    }
  }

  ++indent_level;

  for (const auto& domain : domain_) {
    auto it = subdomain_.find(domain);
    assert(it != subdomain_.end());
    buf << it->second->ToString(indent_level);
  }

  buf << tab << "</" << ReverseParse(name_) << ">\n";

  return buf.str();
}

//////////////////////////////////////////////////////////////////////////////
// Config implementation
//////////////////////////////////////////////////////////////////////////////

Config::Config() : root_("") {}

Config::Config(const Config& other) : root_(other.root_) {}

Config& Config::operator=(const Config& other) {
  if (this != &other) {
    root_ = other.root_;
  }
  return *this;
}

void Config::Parse(std::istream& is) {
  root_.Destroy();

  std::stack<ConfigDomain*> domain_stack;
  domain_stack.push(&root_);

  std::string line;
  while (std::getline(is, line)) {
    line = Common::Trim(line, " \r\n\t");

    if (line.empty()) {
      continue;
    }

    if (line[0] == '#') {
      continue;
    } else if (line[0] == '<') {
      auto pos = line.find_first_of('>');

      if (pos == std::string::npos) {
        throw ConfigException("[Config::Parse]: parse error! line : " + line);
      }

      if (line[1] == '/') {
        std::string name(line.substr(2, pos - 2));

        if (domain_stack.empty()) {
          throw ConfigException("[Config::Parse]: parse error! <" + name +
                                "> hasn't matched domain.");
        }

        if (domain_stack.top()->GetName() != name) {
          throw ConfigException("[Config::Parse]: parse error! <" +
                                domain_stack.top()->GetName() +
                                "> hasn't match <" + name + ">.");
        }

        domain_stack.pop();
      } else {
        std::string name(line.substr(1, pos - 1));
        domain_stack.push(domain_stack.top()->AddSubDomain(name));
      }
    } else {
      domain_stack.top()->SetParamValue(line);
    }
  }

  if (domain_stack.size() != 1) {
    throw ConfigException("[Config::Parse]: parse error : hasn't match");
  }
}

void Config::ParseFile(const std::string& file_name) {
  if (file_name.empty()) {
    throw ConfigException("[Config::ParseFile]: file name is empty");
  }

  std::ifstream ff;
  ff.open(file_name.c_str());
  if (!ff) {
    throw ConfigException("[Config::ParseFile]: fopen fail: " + file_name,
                          errno);
  }

  Parse(ff);
}

void Config::ParseString(const std::string& buffer) {
  std::istringstream iss;
  iss.str(buffer);
  Parse(iss);
}

std::string Config::operator[](const std::string& path) {
  auto dp = ConfigDomain::ParseDomainName(path, true);
  auto* config_domain = SearchConfigDomain(dp.domains_);

  if (config_domain == nullptr) {
    throw ConfigNoParamException("[Config::operator[]] path '" + path +
                                 "' not exists!");
  }

  return config_domain->GetParamValue(dp.param_);
}

std::string Config::Get(const std::string& name,
                        const std::string& default_value) const {
  try {
    auto dp = ConfigDomain::ParseDomainName(name, true);
    const auto* config_domain = SearchConfigDomain(dp.domains_);

    if (config_domain == nullptr) {
      throw ConfigNoParamException("[Config::Get] path '" + name +
                                   "' not exists!");
    }

    return config_domain->GetParamValue(dp.param_);
  } catch (const ConfigNoParamException&) {
    return default_value;
  }
}

bool Config::GetDomainMap(const std::string& path,
                          std::map<std::string, std::string>& m) const {
  auto dp = ConfigDomain::ParseDomainName(path, false);
  const auto* config_domain = SearchConfigDomain(dp.domains_);

  if (config_domain == nullptr) {
    return false;
  }

  m = config_domain->GetParamMap();
  return true;
}

std::map<std::string, std::string> Config::GetDomainMap(
    const std::string& path) const {
  std::map<std::string, std::string> m;

  auto dp = ConfigDomain::ParseDomainName(path, false);
  const auto* config_domain = SearchConfigDomain(dp.domains_);

  if (config_domain != nullptr) {
    m = config_domain->GetParamMap();
  }

  return m;
}

std::vector<std::string> Config::GetDomainKey(const std::string& path) const {
  std::vector<std::string> v;

  auto dp = ConfigDomain::ParseDomainName(path, false);
  const auto* config_domain = SearchConfigDomain(dp.domains_);

  if (config_domain != nullptr) {
    v = config_domain->GetKey();
  }

  return v;
}

bool Config::GetDomainVector(const std::string& path,
                             std::vector<std::string>& domains) const {
  auto dp = ConfigDomain::ParseDomainName(path, false);

  if (dp.domains_.empty()) {
    domains = root_.GetSubDomain();
    return !domains.empty();
  }

  const auto* config_domain = SearchConfigDomain(dp.domains_);

  if (config_domain == nullptr) {
    return false;
  }

  domains = config_domain->GetSubDomain();
  return true;
}

std::vector<std::string> Config::GetDomainVector(
    const std::string& path) const {
  auto dp = ConfigDomain::ParseDomainName(path, false);

  if (dp.domains_.empty()) {
    return root_.GetSubDomain();
  }

  const auto* config_domain = SearchConfigDomain(dp.domains_);

  if (config_domain == nullptr) {
    return std::vector<std::string>();
  }

  return config_domain->GetSubDomain();
}

bool Config::HasDomainVector(const std::string& path) const {
  std::vector<std::string> domains;
  return GetDomainVector(path, domains);
}

ConfigDomain* Config::NewConfigDomain(const std::string& name) {
  return new ConfigDomain(name);
}

ConfigDomain* Config::SearchConfigDomain(
    const std::vector<std::string>& domains) {
  return root_.GetSubConfigDomain(domains.begin(), domains.end());
}

const ConfigDomain* Config::SearchConfigDomain(
    const std::vector<std::string>& domains) const {
  return root_.GetSubConfigDomain(domains.begin(), domains.end());
}

int Config::InsertDomain(const std::string& cur_domain,
                         const std::string& add_domain, bool create) {
  auto dp = ConfigDomain::ParseDomainName(cur_domain, false);
  auto* config_domain = SearchConfigDomain(dp.domains_);

  if (config_domain == nullptr) {
    if (create) {
      config_domain = &root_;

      for (const auto& domain : dp.domains_) {
        config_domain = config_domain->AddSubDomain(domain);
      }
    } else {
      return -1;
    }
  }

  config_domain->AddSubDomain(add_domain);
  return 0;
}

int Config::InsertDomainParam(const std::string& cur_domain,
                              const std::map<std::string, std::string>& params,
                              bool create) {
  auto dp = ConfigDomain::ParseDomainName(cur_domain, false);
  auto* config_domain = SearchConfigDomain(dp.domains_);

  if (config_domain == nullptr) {
    if (create) {
      config_domain = &root_;

      for (const auto& domain : dp.domains_) {
        config_domain = config_domain->AddSubDomain(domain);
      }
    } else {
      return -1;
    }
  }

  config_domain->InsertParamValue(params);
  return 0;
}

std::string Config::ToString() const {
  std::string buffer;

  const auto& msd = root_.GetDomainMap();
  for (const auto& pair : msd) {
    buffer += pair.second->ToString(0);
  }

  return buffer;
}

void Config::JoinConfig(const Config& cf, bool update) {
  std::string buffer;
  if (update) {
    buffer = ToString() + cf.ToString();
  } else {
    buffer = cf.ToString() + ToString();
  }
  ParseString(buffer);
}

}  // namespace tinylib
