// Copyright (c) 2025 tinylib
//
// tc_config.h - Configuration file reader
//
// This module provides functionality for parsing and managing configuration files
// in a hierarchical format similar to XML. Supports nested domains, parameter
// retrieval, and dynamic configuration updates.

#ifndef TINYLIB_CONFIG_H_
#define TINYLIB_CONFIG_H_

#include "tinylib_exception.h"
#include <list>
#include <map>
#include <memory>
#include <stack>
#include <string>
#include <vector>

namespace tinylib {

// Configuration constants
constexpr char kConfigDomainSeparator = '/';
constexpr char kConfigParamBegin = '<';
constexpr char kConfigParamEnd = '>';

/**
 * @brief Configuration file exception class.
 */
struct ConfigException : public Exception {
  explicit ConfigException(const std::string& buffer) : Exception(buffer) {}
  ConfigException(const std::string& buffer, int err)
      : Exception(buffer, err) {}
  ~ConfigException() noexcept override = default;
};

/**
 * @brief Configuration parameter not found exception.
 */
struct ConfigNoParamException : public Exception {
  explicit ConfigNoParamException(const std::string& buffer)
      : Exception(buffer) {}
  ConfigNoParamException(const std::string& buffer, int err)
      : Exception(buffer, err) {}
  ~ConfigNoParamException() noexcept override = default;
};

/**
 * @brief Configuration domain class for managing configuration file sections.
 *
 * Represents a hierarchical domain within a configuration file,
 * containing parameters and nested subdomains.
 */
class ConfigDomain {
 public:
  friend class Config;

  /**
   * @brief Parsed domain path structure.
   */
  struct DomainPath {
    std::vector<std::string> domains_;
    std::string param_;
  };

  /**
   * @brief Constructor.
   * @param line Configuration file line to parse
   */
  explicit ConfigDomain(const std::string& line);

  /**
   * @brief Destructor.
   */
  ~ConfigDomain();

  /**
   * @brief Copy constructor.
   * @param other Another ConfigDomain object
   */
  ConfigDomain(const ConfigDomain& other);

  /**
   * @brief Assignment operator.
   * @param other Another ConfigDomain object
   * @return Reference to this object
   */
  ConfigDomain& operator=(const ConfigDomain& other);

  /**
   * @brief Parse domain name path.
   *
   * Parse a path like "/Main/Domain<Name>" into a DomainPath structure.
   *
   * @param path Configuration domain path string
   * @param with_param Whether the path contains parameters
   * @return DomainPath containing parsed domains and parameters
   * @throws ConfigException if path is invalid
   */
  static DomainPath ParseDomainName(const std::string& path, bool with_param);

  /**
   * @brief Add subdomain.
   *
   * @param name Subdomain name
   * @return Pointer to the added subdomain
   * @throws ConfigException on failure
   */
  ConfigDomain* AddSubDomain(const std::string& name);

  /**
   * @brief Recursively get subdomain.
   *
   * @param begin Iterator pointing to the beginning of domains
   * @param end Iterator pointing to the end of domains
   * @return Pointer to the target subdomain, or nullptr if not found
   */
  ConfigDomain* GetSubConfigDomain(
      std::vector<std::string>::const_iterator begin,
      std::vector<std::string>::const_iterator end);

  const ConfigDomain* GetSubConfigDomain(
      std::vector<std::string>::const_iterator begin,
      std::vector<std::string>::const_iterator end) const;

  /**
   * @brief Get parameter value.
   *
   * @param name Parameter name
   * @return Parameter value
   * @throws ConfigNoParamException if parameter not found
   */
  std::string GetParamValue(const std::string& name) const;

  /**
   * @brief Get parameter map.
   * @return Map containing all parameter name/value pairs
   */
  const std::map<std::string, std::string>& GetParamMap() const {
    return param_;
  }

  /**
   * @brief Get domain map.
   * @return Map of subdomain names to domain pointers
   */
  const std::map<std::string, ConfigDomain*>& GetDomainMap() const {
    return subdomain_;
  }

  /**
   * @brief Set parameter value from configuration line.
   * @param line Configuration line in "name=value" format
   */
  void SetParamValue(const std::string& line);

  /**
   * @brief Insert parameter values if keys don't exist.
   * @param param_map Map containing parameter name/value pairs
   */
  void InsertParamValue(const std::map<std::string, std::string>& param_map);

  /**
   * @brief Destroy and release resources.
   */
  void Destroy();

  /**
   * @brief Get domain name.
   * @return Domain name
   */
  std::string GetName() const;

  /**
   * @brief Set domain name.
   * @param name Domain name
   */
  void SetName(const std::string& name);

  /**
   * @brief Get keys in order as they appear in configuration file.
   * @return Vector containing keys
   */
  std::vector<std::string> GetKey() const;

  /**
   * @brief Get subdomains in order as they appear in configuration file.
   * @return Vector containing subdomain names
   */
  std::vector<std::string> GetSubDomain() const;

  /**
   * @brief Convert to configuration file string format.
   * @param indent_level Tab indentation level
   * @return Configuration string
   */
  std::string ToString(int indent_level) const;

  /**
   * @brief Clone this domain.
   * @return New ConfigDomain pointer
   */
  ConfigDomain* Clone() const { return new ConfigDomain(*this); }

 protected:
  /**
   * @brief Parse escape sequences in string.
   * @param str Input string
   * @return Parsed string
   */
  static std::string Parse(const std::string& str);

  /**
   * @brief Reverse parse string (add escape sequences).
   * @param str Input string
   * @return Escaped string
   */
  static std::string ReverseParse(const std::string& str);

  /**
   * @brief Set parameter value.
   * @param name Parameter name
   * @param value Parameter value
   */
  void SetParamValue(const std::string& name, const std::string& value);

 protected:
  std::string name_;                               // Domain name
  std::map<std::string, std::string> param_;       // Parameter name/value pairs
  std::vector<std::string> key_;                   // Parameter order
  std::map<std::string, ConfigDomain*> subdomain_; // Subdomains
  std::vector<std::string> domain_;                // Subdomain order
};

/**
 * @brief Configuration file parser class.
 *
 * Supports parsing configuration files with hierarchical domains and parameters.
 * Thread-safe for reading, but not for writing operations.
 *
 * Example configuration format:
 *   <Main>
 *     <Domain>
 *       Name = Value
 *     </Domain>
 *   </Main>
 *
 * Access: config["/Main/Domain<Name>"]
 */
class Config {
 public:
  /**
   * @brief Default constructor.
   */
  Config();

  /**
   * @brief Copy constructor.
   * @param other Another Config object
   */
  Config(const Config& other);

  /**
   * @brief Assignment operator.
   * @param other Another Config object
   * @return Reference to this object
   */
  Config& operator=(const Config& other);

  /**
   * @brief Parse configuration file.
   * @param file_name Configuration file name
   * @throws ConfigException on parse error
   */
  void ParseFile(const std::string& file_name);

  /**
   * @brief Parse configuration string.
   * @param buffer Configuration string buffer
   * @throws ConfigException on parse error
   */
  void ParseString(const std::string& buffer);

  /**
   * @brief Get value, throws exception if not found.
   * @param name Parameter path, e.g., "/Main/Domain<Param>"
   * @return Parameter value
   * @throws ConfigException if not found
   */
  std::string operator[](const std::string& name);

  /**
   * @brief Get value with default, returns empty string if not found.
   * @param name Parameter path
   * @param default_value Default value if not found
   * @return Parameter value or default
   */
  std::string Get(const std::string& name,
                  const std::string& default_value = "") const;

  /**
   * @brief Get domain parameter map.
   * @param path Domain path, e.g., "/Main/Domain"
   * @param m Output map for parameters
   * @return true if domain exists
   */
  bool GetDomainMap(const std::string& path,
                    std::map<std::string, std::string>& m) const;

  /**
   * @brief Get domain parameter map.
   * @param path Domain path
   * @return Map of parameters, empty if domain not found
   */
  std::map<std::string, std::string> GetDomainMap(
      const std::string& path) const;

  /**
   * @brief Get domain keys in file order.
   * @param path Domain path
   * @return Vector of keys
   */
  std::vector<std::string> GetDomainKey(const std::string& path) const;

  /**
   * @brief Get subdomain names.
   * @param path Domain path
   * @param domains Output vector for subdomain names
   * @return true if domain exists
   */
  bool GetDomainVector(const std::string& path,
                       std::vector<std::string>& domains) const;

  /**
   * @brief Get subdomain names.
   * @param path Domain path
   * @return Vector of subdomain names
   */
  std::vector<std::string> GetDomainVector(const std::string& path) const;

  /**
   * @brief Check if domain exists.
   * @param path Domain path
   * @return true if domain exists
   */
  bool HasDomainVector(const std::string& path) const;

  /**
   * @brief Insert subdomain at current domain.
   * @param cur_domain Current domain path
   * @param add_domain Subdomain name to add
   * @param create Whether to create parent domains if not exist
   * @return 0 on success, -1 if cur_domain not found and create is false
   */
  int InsertDomain(const std::string& cur_domain, const std::string& add_domain,
                   bool create);

  /**
   * @brief Insert parameters at current domain.
   * @param cur_domain Current domain path
   * @param params Map of parameters to insert
   * @param create Whether to create parent domains if not exist
   * @return 0 on success, -1 if cur_domain not found and create is false
   */
  int InsertDomainParam(const std::string& cur_domain,
                        const std::map<std::string, std::string>& params,
                        bool create);

  /**
   * @brief Merge another configuration into this one.
   * @param cf Configuration to merge
   * @param update If true, update conflicts; if false, keep original
   */
  void JoinConfig(const Config& cf, bool update);

  /**
   * @brief Convert to configuration file string format.
   * @return Configuration string
   */
  std::string ToString() const;

 protected:
  /**
   * @brief Parse configuration from input stream.
   * @param is Input stream
   * @throws ConfigException on parse error
   */
  void Parse(std::istream& is);

  /**
   * @brief Create new ConfigDomain.
   * @param name Domain name
   * @return New ConfigDomain pointer
   */
  ConfigDomain* NewConfigDomain(const std::string& name);

  /**
   * @brief Search for ConfigDomain by path.
   * @param domains Domain path components
   * @return Pointer to ConfigDomain, or nullptr if not found
   */
  ConfigDomain* SearchConfigDomain(const std::vector<std::string>& domains);

  const ConfigDomain* SearchConfigDomain(
      const std::vector<std::string>& domains) const;

 protected:
  ConfigDomain root_;  // Root domain
};

}  // namespace tinylib

#endif  // TINYLIB_CONFIG_H_
