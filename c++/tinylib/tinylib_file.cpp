// Copyright (c) 2025 tinylib
//
// tc_file.cpp - File utility implementation

#include "tinylib_file.h"

#include <cerrno>
#include <cstdio>
#include <cstring>

namespace tinylib {

using std::ifstream;
using std::ios;
using std::ios_base;
using std::istreambuf_iterator;
using std::ofstream;
using std::string;
using std::vector;

ifstream::pos_type File::GetFileSize(const string& full_file_name) {
  ifstream ifs(full_file_name.c_str());
  ifs.seekg(0, ios_base::end);
  return ifs.tellg();
}

bool File::IsAbsolute(const string& full_file_name) {
  if (full_file_name.empty()) {
    return false;
  }
  size_t i = 0;
  while (i < full_file_name.size() && isspace(static_cast<unsigned char>(full_file_name[i]))) {
    ++i;
  }
  return i < full_file_name.size() && full_file_name[i] == '/';
}

bool File::IsFileExist(const string& full_file_name, mode_t file_type) {
  struct stat f_stat;
  if (lstat(full_file_name.c_str(), &f_stat) == -1) {
    return false;
  }
  return (f_stat.st_mode & file_type) != 0;
}

bool File::IsFileExistEx(const string& full_file_name, mode_t file_type) {
  struct stat f_stat;
  if (stat(full_file_name.c_str(), &f_stat) == -1) {
    return false;
  }
  return (f_stat.st_mode & file_type) != 0;
}

bool File::MakeDir(const string& directory_path, mode_t flag) {
  int ret = mkdir(directory_path.c_str(), flag);
  if (ret < 0 && errno == EEXIST) {
    return IsFileExistEx(directory_path, S_IFDIR);
  }
  return ret == 0;
}

bool File::MakeDirRecursive(const string& directory_path, mode_t flag) {
  string simple = SimplifyDirectory(directory_path);
  string::size_type pos = 0;
  for (; pos != string::npos;) {
    pos = simple.find('/', pos + 1);
    if (pos == string::npos) {
      return MakeDir(simple, flag);
    } else {
      string s = simple.substr(0, pos);
      if (!MakeDir(s, flag)) {
        return false;
      }
    }
  }
  return true;
}

int File::SetExecutable(const string& full_file_name, bool can_executable) {
  struct stat f_stat;
  if (stat(full_file_name.c_str(), &f_stat) == -1) {
    return -1;
  }
  mode_t mode = can_executable ? (f_stat.st_mode | S_IXUSR)
                               : (f_stat.st_mode & ~S_IXUSR);
  return chmod(full_file_name.c_str(), mode);
}

bool File::CanExecutable(const string& full_file_name) {
  struct stat f_stat;
  if (stat(full_file_name.c_str(), &f_stat) == -1) {
    return false;
  }
  return (f_stat.st_mode & S_IXUSR) != 0;
}

int File::RemoveFile(const string& full_file_name, bool recursive) {
  string path = SimplifyDirectory(full_file_name);
  if (IsFileExist(path, S_IFDIR)) {
    if (recursive) {
      vector<string> files;
      ListDirectory(path, files, false);
      for (const auto& f : files) {
        RemoveFile(f, recursive);
      }
      if (path != "/") {
        return (::rmdir(path.c_str()) == -1) ? -1 : 0;
      }
    } else {
      return (::rmdir(path.c_str()) == -1) ? -1 : 0;
    }
  } else {
    return (::remove(path.c_str()) == -1) ? -1 : 0;
  }
  return 0;
}

string File::SimplifyDirectory(const string& path) {
  string result = path;
  string::size_type pos;

  pos = 0;
  while ((pos = result.find("//", pos)) != string::npos) {
    result.erase(pos, 1);
  }
  pos = 0;
  while ((pos = result.find("/./", pos)) != string::npos) {
    result.erase(pos, 2);
  }
  while (result.substr(0, 4) == "/../") {
    result.erase(0, 3);
  }
  if (result == "/.") {
    return result.substr(0, result.size() - 1);
  }
  if (result.size() >= 2 &&
      result.substr(result.size() - 2, 2) == "/.") {
    result.erase(result.size() - 2, 2);
  }
  if (result == "/") {
    return result;
  }
  if (!result.empty() && result[result.size() - 1] == '/') {
    result.erase(result.size() - 1);
  }
  if (result == "/..") {
    result = "/";
  }
  return result;
}

// LoadToString: public API name (was GetFileContent)
string File::LoadToString(const string& full_file_name) {
  ifstream ifs(full_file_name.c_str());
  return string(istreambuf_iterator<char>(ifs), istreambuf_iterator<char>());
}

void File::SaveToFile(const string& full_file_name, const string& file_data) {
  ofstream ofs(full_file_name.c_str());
  ofs << file_data;
  ofs.close();
}

int File::SaveToFile(const string& full_file_name, const char* file_data,
                     size_t length) {
  FILE* fp = fopen(full_file_name.c_str(), "wb");
  if (fp == nullptr) {
    return -1;
  }
  size_t ret = fwrite(static_cast<const void*>(file_data), 1, length, fp);
  fclose(fp);
  return (ret == length) ? 0 : -1;
}

string File::GetExePath() {
#if defined(__linux__)
  const string proc = "/proc/self/exe";
  char buf[2048] = {'\0'};
  int count = static_cast<int>(readlink(proc.c_str(), buf, sizeof(buf) - 1));
  if (count < 0) {
    throw FileException("[File::GetExePath] could not get exe path", errno);
  }
  buf[count] = '\0';
  return buf;
#elif defined(__APPLE__)
  char buf[2048] = {'\0'};
  uint32_t size = sizeof(buf);
  if (_NSGetExecutablePath(buf, &size) != 0) {
    throw FileException("[File::GetExePath] buffer too small", errno);
  }
  return buf;
#else
  throw FileException("[File::GetExePath] unsupported platform", 0);
#endif
}

string File::ExtractFileName(const string& full_file_name) {
  if (full_file_name.empty()) {
    return "";
  }
  string::size_type pos = full_file_name.rfind('/');
  if (pos == string::npos) {
    return full_file_name;
  }
  return full_file_name.substr(pos + 1);
}

string File::ExtractFilePath(const string& full_file_name) {
  if (full_file_name.empty()) {
    return "./";
  }
  for (size_t pos = full_file_name.size(); pos != 0; --pos) {
    if (full_file_name[pos - 1] == '/') {
      return full_file_name.substr(0, pos);
    }
  }
  return "./";
}

string File::ExtractFileExt(const string& full_file_name) {
  string::size_type pos = full_file_name.rfind('.');
  if (pos == string::npos) {
    return "";
  }
  return full_file_name.substr(pos + 1);
}

string File::ExcludeFileExt(const string& full_file_name) {
  string::size_type pos = full_file_name.rfind('.');
  if (pos == string::npos) {
    return full_file_name;
  }
  return full_file_name.substr(0, pos);
}

string File::ReplaceFileExt(const string& full_file_name, const string& ext) {
  return ExcludeFileExt(full_file_name) + "." + ext;
}

string File::ExtractUrlFilePath(const string& url) {
  string lower_url = url;
  for (auto& c : lower_url) {
    c = static_cast<char>(tolower(static_cast<unsigned char>(c)));
  }

  string::size_type pos = lower_url.find("http://");
  if (pos == 0) {
    pos += strlen("http://");
  } else {
    pos = 0;
  }

  for (; pos < url.size(); ++pos) {
    if (url[pos] == '/') {
      if (pos < url.size() - 1) {
        return url.substr(pos + 1);
      } else {
        return "";
      }
    }
  }
  return "";
}

size_t File::ScanDir(const string& file_path, vector<string>& match_files,
                     FileSelectFunc select_func, int max_size) {
  match_files.clear();
  struct dirent** namelist = nullptr;
  int n = scandir(file_path.c_str(), &namelist, select_func, alphasort);
  if (n < 0) {
    return 0;
  }
  for (int i = 0; i < n; ++i) {
    if (max_size > 0 && static_cast<int>(match_files.size()) >= max_size) {
      free(namelist[i]);
    } else {
      match_files.push_back(namelist[i]->d_name);
      free(namelist[i]);
    }
  }
  free(namelist);
  return match_files.size();
}

void File::ListDirectory(const string& path, vector<string>& files,
                         bool recursive) {
  vector<string> tf;
  ScanDir(path, tf, nullptr, 0);
  for (const auto& name : tf) {
    if (name == "." || name == "..") {
      continue;
    }
    string s = path + "/" + name;
    files.push_back(SimplifyDirectory(s));
    if (recursive && IsFileExist(s, S_IFDIR)) {
      ListDirectory(s, files, recursive);
    }
  }
}

void File::CopyFile(const string& exist_file, const string& new_file,
                    bool remove) {
  if (File::IsFileExist(exist_file, S_IFDIR)) {
    File::MakeDir(new_file);
    vector<string> tf;
    File::ScanDir(exist_file, tf, nullptr, 0);
    for (const auto& name : tf) {
      if (name == "." || name == "..") {
        continue;
      }
      CopyFile(exist_file + "/" + name, new_file + "/" + name, remove);
    }
  } else {
    if (remove) {
      std::remove(new_file.c_str());
    }
    ifstream fin(exist_file.c_str());
    if (!fin) {
      throw FileException("[File::CopyFile] open src error: " + exist_file,
                          errno);
    }
    ofstream fout(new_file.c_str());
    if (!fout) {
      throw FileException("[File::CopyFile] open dst error: " + new_file,
                          errno);
    }
    struct stat f_stat;
    if (stat(exist_file.c_str(), &f_stat) == -1) {
      throw FileException("[File::CopyFile] stat error: " + exist_file, errno);
    }
    chmod(new_file.c_str(), f_stat.st_mode);
    fout << fin.rdbuf();
  }
}

}  // namespace tinylib
