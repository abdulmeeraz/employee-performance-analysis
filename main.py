import numpy as np

# Employee data
# Columns: [Hours Worked, Tasks Completed, Error Count, Performance Score]
data = np.array([
    [160, 40, 2, 85],
    [150, 35, 5, 78],
    [170, 50, 1, 92],
    [140, 30, 6, 70],
    [180, 55, 0, 95],
    [165, 45, 3, 88]
])

print("Original Dataset:\n", data)

# 1. Dataset overview
print("\nNumber of employees:", data.shape[0])
print("Number of features:", data.shape[1])

# 2. Column-wise analysis
print("\nAverage hours worked:", np.mean(data[:, 0]))
print("Average tasks completed:", np.mean(data[:, 1]))
print("Total errors:", np.sum(data[:, 2]))
print("Average performance score:", np.mean(data[:, 3]))

# 3. Performance filtering
high_performers = data[data[:, 3] >= 85]
low_error_employees = data[data[:, 2] <= 2]

print("\nHigh performing employees:\n", high_performers)
print("\nEmployees with low error count:\n", low_error_employees)

# 4. Best and worst performer
best_employee = data[data[:, 3] == np.max(data[:, 3])]
worst_employee = data[data[:, 3] == np.min(data[:, 3])]

print("\nBest performer:\n", best_employee)
print("Worst performer:\n", worst_employee)

# 5. Bonus rule application
bonus_mask = (data[:, 3] >= 90) & (data[:, 2] <= 1)
data[bonus_mask, 3] += 5

print("\nUpdated dataset after bonus:\n", data)

# 6. Final metric
print("New average performance score:", np.mean(data[:, 3]))
