# check_installation.py
import pkg_resources

# List all installed packages
installed_packages = [pkg.key for pkg in pkg_resources.working_set]
installed_packages.sort()

print("Installed packages:")
for pkg in installed_packages:
    print(f"  {pkg}")

# Check specific LangChain packages
langchain_packages = [pkg for pkg in installed_packages if 'langchain' in pkg]
print("\nLangChain-related packages:")
for pkg in langchain_packages:
    print(f"  {pkg}")