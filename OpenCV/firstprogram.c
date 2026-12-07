#include <iostream>

class Car {
public:
  // Data members (properties of the Car object)
  std::string brand;
  std::string model;
  int year;

  // Member function (action the Car object can perform)
  void displayDetails() {
    std::cout << "Brand: " << brand << std::endl;
    std::cout << "Model: " << model << std::endl;
    std::cout << "Year: " << year << std::endl;
  }
};

int main() {
  // Create an object of the Car class named 'myCar'
  Car myCar;

  // Set values for the data members of 'myCar'
  myCar.brand = "Ford";
  myCar.model = "Mustang";
  myCar.year = 2023;

  // Call the member function to display the Car details
  myCar.displayDetails();

  return 0;
}
