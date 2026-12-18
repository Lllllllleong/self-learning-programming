package medium

import (
	"cmp"
	"container/heap"
	"math"

	//
	// "testing/quick"
	"slices"

	// "iter"
	"sort"
	"strings"
)

type TreeNode struct {
	Val   int
	Left  *TreeNode
	Right *TreeNode
}

/*
============================================================

============================================================
Time Complexity: O()
Space Complexity: O()
*/

/*
============================================================
2039. The Time When the Network Becomes Idle
============================================================
Time Complexity: O(n + m), where m = len(edges)
Space Complexity: O(n + m)
*/
func networkBecomesIdle(edges [][]int, patience []int) int {
	n := len(patience)
	graph := make([][]int, n)
	for _, edge := range edges {
		u, v := edge[0], edge[1]
		graph[u] = append(graph[u], v)
		graph[v] = append(graph[v], u)
	}

	tts := make([]int, n)
	for i := range tts {
		tts[i] = -1
	}
	tts[0] = 0

	queue := []int{0}
	for len(queue) > 0 {
		currentServer := queue[0]
		queue = queue[1:]

		for _, adjServer := range graph[currentServer] {
			if tts[adjServer] != -1 {
				continue
			}

			tts[adjServer] = tts[currentServer] + 1
			queue = append(queue, adjServer)
		}
	}

	output := 0
	for server := 1; server < n; server++ {
		roundTrip := tts[server] * 2
		p := patience[server]
		lastSend := ((roundTrip - 1) / p) * p
		output = max(output, lastSend+roundTrip)
	}
	return output + 1
}

/*
============================================================
209. Minimum Size Subarray Sum
============================================================
Time Complexity: O(n)
Space Complexity: O(1)
*/
func minSubArrayLen(target int, nums []int) int {
	n, i, j, sum, output := len(nums), 0, 0, nums[0], math.MaxInt

	for i < n {
		for sum < target && (j+1) < n {
			j++
			sum += nums[j]
		}

		if (sum >= target) {
			output = min(output, j - i + 1)
		}

		sum -= nums[i]
		i++
	}

	if output == math.MaxInt {
		output = 0
	}

	return output
}

/*
============================================================
1466. Reorder Routes to Make All Paths Lead to the City Zero
============================================================
Time Complexity: O(n)
Space Complexity: O(n)
*/
func minReorder(n int, connections [][]int) int {
	toMap, fromMap, seen := make(map[int][]int), make(map[int][]int), make([]bool, n)
	for _, connection := range connections {
		a, b := connection[0], connection[1]
		toMap[a] = append(toMap[a], b)
		fromMap[b] = append(fromMap[b], a)
	}

	output := 0
	queue := []int{0}
	seen[0] = true

	for len(queue) > 0 {
		currentCity := queue[0]
		queue = queue[1:]
		seen[currentCity] = true
		
		for _, v := range toMap[currentCity] {
			if !seen[v] {
				queue = append(queue, v)				
				seen[v] = true
				output++
			}
		}

		for _, v := range fromMap[currentCity] {
			if !seen[v] {
				queue = append(queue, v)				
			}
		}
		
	}

	return output
}

/*
============================================================
1177. Can Make Palindrome from Substring
============================================================
Time Complexity: O(n + q), where q = len(queries)
Space Complexity: O(n)
*/
func canMakePaliQueries(s string, queries [][]int) []bool {
	n := len(s)
	charDP := make([][]int, n+1)
	charCount := make([]int, 26)
	charDP[0] = slices.Clone(charCount)
	
	for i, r := range []rune(s) {
		charCount[r-'a']++
		charDP[i+1] = slices.Clone(charCount)
	}

	output := make([]bool, len(queries))

	for i, query := range queries {
		l, r, k := query[0], query[1], query[2]
		oddCount := 0

		for j := range 26 {
			if (charDP[r+1][j] - charDP[l][j]) % 2 == 1 {
				oddCount++
			}
		}

		output[i] = oddCount/2 <= k
	}

	return output
}

/*
============================================================
743. Network Delay Time
============================================================
Time Complexity: O(n * 2^n)
Space Complexity: O(2^n)
*/
func networkDelayTime(times [][]int, n int, k int) int {
	// 1 to n nodes, indexed 1
	graph := make([][][]int, n+1)
	for _, edge := range times {
		graph[edge[0]] = append(graph[edge[0]], edge)
	}

	arrivalTimes := make([]int, n+1)
	for i := range arrivalTimes {
		arrivalTimes[i] = math.MaxInt
	}
	arrivalTimes[0] = 0

	// {node, arrTime}
	queue := [][]int{}
	queue = append(queue, []int{k, 0})

	for len(queue) > 0 {
		currentNode, currentTime := queue[0][0], queue[0][1]
		queue = queue[1:]

		if (arrivalTimes[currentNode] < currentTime) {
			continue
		}

		arrivalTimes[currentNode] = currentTime

		for _, edge := range graph[currentNode] {
			dst, delay := edge[1], edge[2]

			if (arrivalTimes[dst] <= currentTime + delay) {
				continue
			}

			queue = append(queue, []int{dst, currentTime + delay})
		}
	}

	minTime := 0

	for _, arrivalTime := range arrivalTimes {
		minTime = max(minTime, arrivalTime)
	}

	if (minTime == math.MaxInt) {
		return -1
	}

	return minTime
}

/*
============================================================
2762. Continuous Subarrays
============================================================
Time Complexity: O(n)
Space Complexity: O(1)
*/
func continuousSubarrays(nums []int) int64 {
	var minDQ, maxDQ []int
	var output int64
	i := 0
	for j, v := range nums {
		for len(minDQ) > 0 && nums[minDQ[len(minDQ)-1]] >= v {
			minDQ = minDQ[:len(minDQ)-1]
		}
		for len(maxDQ) > 0 && nums[maxDQ[len(maxDQ)-1]] <= v {
			maxDQ = maxDQ[:len(maxDQ)-1]
		}
		minDQ = append(minDQ, j)
		maxDQ = append(maxDQ, j)

		for nums[maxDQ[0]]-nums[minDQ[0]] > 2 {
			i++
			if minDQ[0] < i {
				minDQ = minDQ[1:]
			}
			if maxDQ[0] < i {
				maxDQ = maxDQ[1:]
			}
		}
		output += int64(j - i + 1)
	}
	return output
}

/*
============================================================
2944. Minimum Number of Coins for Fruits
============================================================
Time Complexity: O(n)
Space Complexity: O(n)
*/
func minimumCoins(prices []int) int {
	n := len(prices)
	dq, dp := []int{n}, make([]int, n+1)

	for i := n-1; i >= 0; i-- {
		upperEligible := i + (i + 2)

		// Remove ineligible
		for len(dq) > 0 && dq[0] > upperEligible {
			dq = dq[1:]
		}

		// Record best
		dp[i] = prices[i] + dp[dq[0]]
		// Remove eligible which are worse than the current best
		for len(dq) > 0 && dp[dq[len(dq)-1]] > dp[i] {
			dq = dq[:len(dq)-1]
		}
		// Add the current best to eligible queue
		dq = append(dq, i)
	}

	return dp[0]
}

/*
============================================================
3751. Total Waviness of Numbers in Range I
============================================================
Time Complexity: O(num2)
Space Complexity: O(num2)
*/
func totalWaviness(num1 int, num2 int) int {
	dpMap := make([]int, num2 + 1)
	sum := 0
	
	for i := 100; i <= num2; i++ {
		tmp := i
		c := tmp % 10
		tmp /= 10
		prior := tmp
		b := tmp % 10
		tmp /= 10
		a := tmp % 10

		if a < b && b > c || a > b && b < c {
			dpMap[i] = dpMap[prior] + 1
		} else {
			dpMap[i] = dpMap[prior]
		}

		if i >= num1 {
			sum += dpMap[i]
		}
	}

	return sum
}

/*
============================================================
739. Daily Temperatures
============================================================
Time Complexity: O(n)
Space Complexity: O(n)
*/
func dailyTemperatures(temperatures []int) []int {
	n := len(temperatures)
	stack := []int{}
	output := make([]int, n)

	for i := n-1; i >= 0; i-- {
		temp := temperatures[i]

		for len(stack) > 0 && temperatures[stack[len(stack)-1]] <= temp {
			stack = stack[:len(stack)-1]
		}

		if len(stack) == 0 {
			output[i] = 0
		} else {
			output[i] = stack[len(stack)-1] - i
		}

		stack = append(stack, i)
	}

	return output
}

/*
============================================================
3951. Minimum Energy to Maintain Brightness
============================================================
Time Complexity: O(m log m), where m = len(intervals)
Space Complexity: O(log m)
*/
func minEnergy(n int, brightness int, intervals [][]int) int64 {
	minBulbs := brightness / 3
	if (brightness % 3) != 0 {
		minBulbs++
	}

	slices.SortFunc(intervals, func(a, b []int) int {
		return cmp.Compare(a[0], b[0])
	})

	var totalTime int64
	start, end := intervals[0][0], intervals[0][1]
	for _, interval := range intervals[1:] {
		if interval[0] <= end {
			end = max(end, interval[1])
		} else {
			totalTime += int64(end - start + 1)
			start, end = interval[0], interval[1]
		}
	}
	totalTime += int64(end - start + 1)

	return totalTime * int64(minBulbs)
}

/*
============================================================
2924. Find Champion II
============================================================
Time Complexity: O(n + m), where m = len(edges)
Space Complexity: O(n)
*/
func findChampion(n int, edges [][]int) int {
	inSlice := make([]int, n)
	for _, edge := range edges {
		inSlice[edge[1]]++
	}

	counter, output := 0, -1
	for i, v := range inSlice {
		if v == 0 {
			counter++
			output = i
		}
	}

	if counter == 1 {
		return output
	}
	return -1
}

/*
============================================================
1007. Minimum Domino Rotations For Equal Row
============================================================
Time Complexity: O(n)
Space Complexity: O(1)
*/
func minDominoRotations(tops []int, bottoms []int) int {
	n := len(tops)
	// freqMap[v] = number of dominoes containing v on either face
	freqMap, topFreqMap, botFreqMap := make(map[int]int), make(map[int]int), make(map[int]int)
	for i, t := range tops {
		b := bottoms[i]
		freqMap[t]++
		// A double only counts once, otherwise it would be counted twice for the same domino
		if t != b {
			freqMap[b]++
		}
		topFreqMap[t]++
		botFreqMap[b]++
	}
	eligibleSlice := []int{}
	for k, v := range freqMap {
		if v == n {
			eligibleSlice = append(eligibleSlice, k)
		}
	}
	if len(eligibleSlice) == 0 {
		return -1
	}
	output := math.MaxInt32
	for _, v := range eligibleSlice {
		// Rotate every domino whose top (or bottom) is not already v
		allTop := n - topFreqMap[v]
		allBot := n - botFreqMap[v]
		output = min(output, min(allTop, allBot))
	}
	return output
}

/*
============================================================
2981. Find Longest Special Substring That Occurs Thrice I
2982. Find Longest Special Substring That Occurs Thrice II
============================================================
Time Complexity: O(n)
Space Complexity: O(n)
*/
func maximumLength(s string) int {
	runes := []rune(s)
	// dp[c][l] = occurrences of the special substring made of c with length l
	dp := make([][]int, 26)
	for i := range dp {
		dp[i] = make([]int, len(runes)+1)
	}

	for i := 0; i < len(runes); i++ {
		currentRune := runes[i]
		currentCount := 1
		for i < len(runes)-1 && runes[i+1] == currentRune {
			currentCount++
			i++
		}
		// A run of length L contains L-l+1 substrings of length l
		for l := 1; l <= currentCount; l++ {
			dp[currentRune-'a'][l] += currentCount - l + 1
		}
	}

	currentMax := -1
	for c := range dp {
		for l := 1; l < len(dp[c]); l++ {
			if dp[c][l] >= 3 {
				currentMax = max(currentMax, l)
			}
		}
	}

	return currentMax
}

/*
============================================================
1003. Check If Word Is Valid After Substitutions
============================================================
Time Complexity: O(n)
Space Complexity: O(n)
*/
func isValid(s string) bool {
	runes := []rune(s)

	i := 0
	for i >= 0 && i < len(runes) {
		i = aCheck(runes, i)
	}
	return i == len(runes)
}


func aCheck(runes []rune, i int) int {
	if i < 0 || i == len(runes) {
		return i
	}
	if runes[i] != 'a' {
		return -1
	}
	return bCheck(runes, i+1)
}

func bCheck(runes []rune, i int) int {
	if i < 0 || i >= len(runes) {
		return -1
	}
	if runes[i] == 'a' {
		return bCheck(runes, aCheck(runes, i))
	}
	if runes[i] == 'c' {
		return -1
	}
	return cCheck(runes, i+1)
}

func cCheck(runes []rune, i int) int {
	if i < 0 || i >= len(runes) {
		return -1
	}
	if runes[i] == 'a' {
		return cCheck(runes, aCheck(runes, i))
	}
	if runes[i] == 'b' {
		return -1
	}
	return i+1
}


/*
============================================================
2343. Query Kth Smallest Trimmed Number
============================================================
Time Complexity: O(m^2 * n log n + q), where n = len(nums), m = len(nums[i]), q = len(queries)
Space Complexity: O(m * n)
*/
func smallestTrimmedNumbers(nums []string, queries [][]int) []int {
	maxDigits := len(nums[0])
	n := len(nums)
	output := []int{}

	dp := make([][]int, maxDigits)
	indexSlice := make([]int, n)
	for i := range indexSlice {
		indexSlice[i] = i
	}

	trimmedStrings := make([]string, n)
	for i := range maxDigits {
		for j, str := range nums {
			last := str[len(str)-1:]
			trimmedStrings[j] = last + trimmedStrings[j]
			nums[j] = str[:len(str)-1]
		}
		
		iSlice := slices.Clone(indexSlice)
		slices.SortStableFunc(iSlice, func(i, j int) int {
			return cmp.Compare(trimmedStrings[i], trimmedStrings[j])
		})

		dp[i] = iSlice
	}

	for _, query := range queries {
		k, trim := query[0], query[1]
		output = append(output, dp[trim-1][k-1])
	}

	return output
}


/*
============================================================
2958. Length of Longest Subarray With at Most K Frequency
============================================================
Time Complexity: O(n)
Space Complexity: O(n)
*/
func maxSubarrayLength(nums []int, k int) int {
	n, maxLength := len(nums), 0
	left, right := 0, 0
	freqMap := make(map[int]int)
	for right < n {
		num := nums[right]
		freqMap[num]++

		for freqMap[num] > k {
			freqMap[nums[left]]--
			left++
		}

		maxLength = max(maxLength, right - left + 1)
		right++
	}
	return maxLength
}


/*
============================================================
1042. Flower Planting With No Adjacent
============================================================
Time Complexity: O(n + E)
Space Complexity: O(n + E)
*/
func gardenNoAdj(n int, paths [][]int) []int {
	adj := make([][]int, n)
	for _, p := range paths {
		a, b := p[0]-1, p[1]-1
		adj[a] = append(adj[a], b)
		adj[b] = append(adj[b], a)
	}

	output := make([]int, n)
	for i := 0; i < n; i++ {
		var used int
		for _, v := range adj[i] {
			used |= 1 << output[v]
		}
		for f := 1; f <= 4; f++ {
			if used&(1<<f) == 0 {
				output[i] = f
				break
			}
		}
	}
	return output
}

/*
============================================================
1170. Compare Strings by Frequency of the Smallest Character
============================================================
Time Complexity: O((N+M) * L log L), where N = len(words), M = len(queries), L = max string length (sorting each string dominates)
Space Complexity: O(M + L), for the output slice and the temporary rune slice sorted per string
*/
func numSmallerByFrequency(queries []string, words []string) []int {
	countSlice, output := make([]int, 12), []int{}

	for _, word := range words {
		smallestCount := countSmallestFrequency(word)
		countSlice[smallestCount]++
	}

	for i := 10; i >= 0; i-- {
		countSlice[i] = countSlice[i] + countSlice[i+1]
	}

	for _, query := range queries {
		currentCount := countSmallestFrequency(query)
		output = append(output, countSlice[currentCount+1])
	}

	return output
}

func countSmallestFrequency(s string) int {
	runes := []rune(s)
	slices.Sort(runes)
	counter := 1

	for i := 1; i < len(runes) && runes[i] == runes[i-1]; i++ {
		counter++
	}

	return counter
}

/*
============================================================
1276. Number of Burgers with No Waste of Ingredients
============================================================
Time Complexity: O()
Space Complexity: O()
*/
func numOfBurgers(tomatoSlices int, cheeseSlices int) []int {
	// Small bogir (2 tomat, 1 chee)
	// Jumbo bogir (4 tomat, 1 chee)
	low, high := 0, cheeseSlices
	for low <= high {
		mid := low + (high-low)/2
		need := 4*mid + 2*(cheeseSlices-mid)
		if need == tomatoSlices {
			return []int{mid, cheeseSlices - mid}
		} else if need > tomatoSlices {
			high = mid - 1
		} else {
			low = mid + 1
		}
	}
	return []int{}
}

/*
============================================================
1901. Find a Peak Element II
============================================================
Time Complexity: O(mn)
Space Complexity: O(mn)
*/
func findPeakGrid(mat [][]int) []int {
	return findPeak(mat, 0, 0)
}

func findPeak(matrix [][]int, y, x int) []int {
	output := []int{y, x}

	neighbours := [][]int{
		[]int{-1, 0},
		[]int{0, 1},
		[]int{1, 0},
		[]int{0, -1}}

	for _, v := range neighbours {
		currentNeighbour := getPeakNeighbours(matrix, y+v[0], x+v[1])
		if matrix[y][x] < currentNeighbour {
			return findPeak(matrix, y+v[0], x+v[1])
		}
	}

	return output
}

func getPeakNeighbours(matrix [][]int, y, x int) int {
	yMax, xMax := len(matrix), len(matrix[0])

	if y < 0 || x < 0 || y >= yMax || x >= xMax {
		return -1
	} else {
		return matrix[y][x]
	}
}

/*
============================================================
131. Palindrome Partitioning
============================================================
Time Complexity: O(n * 2^n)
Space Complexity: O(n * 2^n)
*/
func partition(s string) [][]string {
	epMap := make(map[int][]int)
	n := len(s)

	for i := range n {
		left, right := i, i+1
		for left >= 0 && right < n && s[left] == s[right] {
			epMap[left] = append(epMap[left], right+1)
			left--
			right++
		}
		left, right = i, i
		for left >= 0 && right < n && s[left] == s[right] {
			epMap[left] = append(epMap[left], right+1)
			left--
			right++
		}
	}

	output := [][]string{}

	var buildPartitionSlice func(partitions []string, i int)
	buildPartitionSlice = func(partitions []string, i int) {
		if i >= n {
			output = append(output, partitions)
			return
		}
		endPoints := epMap[i]
		for _, v := range endPoints {
			partitionsCopy := make([]string, len(partitions))
			copy(partitionsCopy, partitions)
			partitionsCopy = append(partitionsCopy, s[i:v])
			buildPartitionSlice(partitionsCopy, v)

		}

	}

	buildPartitionSlice([]string{}, 0)

	return output
}

/*
============================================================
3814. Maximum Capacity Within Budget
============================================================
Time Complexity: O(n log n)
Space Complexity: O(n)
*/
func maxCapacity(costs []int, capacity []int, budget int) int {
	M := len(costs)
	machines := make([][]int, 0, M)
	for i := range M {
		machines = append(machines, []int{costs[i], capacity[i]})
	}

	slices.SortFunc(machines, func(a, b []int) int {
		if a[0] != b[0] {
			return cmp.Compare(a[0], b[0])
		}
		return cmp.Compare(a[1], b[1])
	})

	stack := [][]int{}
	output := 0

	for _, machine := range machines {
		currentCost, currentCapacity := machine[0], machine[1]
		if currentCost < budget {
			output = max(output, currentCapacity)
		}
		for len(stack) > 0 && (stack[len(stack)-1][0]+currentCost) >= budget {
			stack = stack[:len(stack)-1]
		}

		if len(stack) > 0 {
			output = max(output, currentCapacity+stack[len(stack)-1][1])
			stack = append(stack, []int{currentCost, max(currentCapacity, stack[len(stack)-1][1])})
		} else {
			stack = append(stack, []int{currentCost, currentCapacity})
		}
	}
	return output
}

/*
============================================================
1433. Check If a String Can Break Another String
============================================================
Time Complexity: O(n log n)
Space Complexity: O(1)
*/
func checkIfCanBreak(s1 string, s2 string) bool {
	r1, r2 := []rune(s1), []rune(s2)
	b1, b2 := true, true
	slices.Sort(r1)
	slices.Sort(r2)
	for i := range r1 {
		x, y := r1[i], r2[i]
		b1 = b1 && x <= y
		b2 = b2 && x >= y
	}
	return b1 || b2
}

/*
============================================================
1927. Sum Game
============================================================
Time Complexity: O(n)
Space Complexity: O(1)
*/
func sumGame(num string) bool {
	diff := 0
	balance := 0
	n := len(num)
	for i := 0; i < n; i++ {
		multiplier := 1
		if i >= n/2 {
			multiplier = -1
		}
		if num[i] == '?' {
			balance += multiplier
		} else {
			digit := int(num[i] - '0')
			diff += digit * multiplier
		}
	}
	if (balance % 2) != 0 {
		return true
	}
	if 2*diff+balance*9 == 0 {
		return false
	}
	return true
}

/*
============================================================
3361. Shift Distance Between Two Strings
============================================================
Time Complexity: O(n)
Space Complexity: O(1)
*/
func shiftDistance(s string, t string, nextCost []int, previousCost []int) int64 {
	var minCost [26][26]int64
	for i := 0; i < 26; i++ {
		for j := 0; j < 26; j++ {
			if i == j {
				minCost[i][j] = 0
				continue
			}
			var forwardCost int64 = 0
			curr := i
			for curr != j {
				forwardCost += int64(nextCost[curr])
				curr = (curr + 1) % 26
			}
			var backwardCost int64 = 0
			curr = i
			for curr != j {
				backwardCost += int64(previousCost[curr])
				curr = (curr - 1 + 26) % 26
			}
			minCost[i][j] = min(forwardCost, backwardCost)

		}
	}
	var totalCost int64 = 0
	for i := 0; i < len(s); i++ {
		from := int(s[i] - 'a')
		to := int(t[i] - 'a')
		totalCost += minCost[from][to]
	}
	return totalCost
}

/*
============================================================
2750. Ways to Split Array Into Good Subarrays
============================================================
Time Complexity: O(n)
Space Complexity: O(1)
*/
func numberOfGoodSubarraySplits(nums []int) int {
	const mod = 1_000_000_007
	output := 0
	prior := -1
	for i, v := range nums {
		if v == 1 {
			if prior != -1 {
				output = ((i - prior) * output) % mod
			}
			prior = i
			output = max(output, 1)
		}

	}
	return output
}

/*
============================================================
2316. Count Unreachable Pairs of Nodes in an Undirected Graph
============================================================
Time Complexity: O(n + e)
Space Complexity: O(n + e)
*/
func countPairs(n int, edges [][]int) int64 {
	flagSlice := make([]bool, n)
	graph := make([][]int, n)
	ccSlice := []int{}
	for _, edge := range edges {
		a, b := edge[0], edge[1]
		graph[a] = append(graph[a], b)
		graph[b] = append(graph[b], a)
	}
	for i := 0; i < n; i++ {
		if flagSlice[i] {
			continue
		}
		flagSlice[i] = true
		queue := []int{i}
		ccSize := 1
		for len(queue) > 0 {
			node := queue[0]
			queue = queue[1:]
			for _, nextNode := range graph[node] {
				if !flagSlice[nextNode] {
					flagSlice[nextNode] = true
					queue = append(queue, nextNode)
					ccSize++
				}
			}
		}
		ccSlice = append(ccSlice, ccSize)
	}
	var output int64
	remainingNodes := int64(n)
	for _, size := range ccSlice {
		size64 := int64(size)
		remainingNodes -= size64
		output += size64 * remainingNodes
	}
	return output
}

/*
============================================================
1887. Reduction Operations to Make the Array Elements Equal
============================================================
Time Complexity: O(n log n)
Space Complexity: O(1)
*/
func reductionOperations(nums []int) int {
	sort.Ints(nums)
	var output int
	for i := len(nums) - 2; i >= 0; i-- {
		if nums[i] == nums[i+1] {
			continue
		}
		output += len(nums) - (i + 1)
	}
	return output
}

/*
============================================================
1846. Maximum Element After Decreasing and Rearranging
============================================================
Time Complexity: O(n)
Space Complexity: O(n)
*/
func maximumElementAfterDecrementingAndRearranging(arr []int) int {
	slices.Sort(arr)
	count := 0
	for _, v := range arr {
		if v > count {
			count++
		}
	}
	return count
}

/*
============================================================
3775. Reverse Words With Same Vowel Count
============================================================
Time Complexity: O(n)
Space Complexity: O(n)
*/
func reverseWords(s string) string {
	var sb strings.Builder
	words := strings.Fields(s)
	vowelSet := map[rune]struct{}{
		'a': struct{}{},
		'e': struct{}{},
		'i': struct{}{},
		'o': struct{}{},
		'u': struct{}{},
	}
	vowelCount := 0
	for _, rune := range []rune(words[0]) {
		if _, ok := vowelSet[rune]; ok {
			vowelCount++
		}
	}
	sb.WriteString(words[0])
	sb.WriteString(" ")

	for i := 1; i < len(words); i++ {
		runes := []rune(words[i])
		vowelCounter := 0
		for _, rune := range runes {
			if _, ok := vowelSet[rune]; ok {
				vowelCounter++
			}
		}
		if vowelCounter == vowelCount {
			for i := len(runes) - 1; i >= 0; i-- {
				sb.WriteRune(runes[i])
			}
		} else {
			for i := 0; i < len(runes); i++ {
				sb.WriteRune(runes[i])
			}
		}
		sb.WriteRune(' ')

	}
	return strings.Trim(sb.String(), " ")
}

/*
============================================================
3857. Minimum Cost to Split into Ones
============================================================
Time Complexity: O()
Space Complexity: O()
*/
func minCost(n int) int {
	n--
	return n * (n + 1) / 2
}

/*
============================================================
3719. Longest Balanced Subarray I
============================================================
Time Complexity: O(n^2)
Space Complexity: O(n)
*/
func longestBalanced(nums []int) int {
	n, output := len(nums), 0
	seenSetDP, parityDP := make([]map[int]struct{}, n), make([]int, n)
	for i := range seenSetDP {
		seenSetDP[i] = make(map[int]struct{})
	}
	for i := n - 1; i >= 0; i-- {
		num := nums[i]
		j := i
		for j < n {
			parity := 1 - (num&1)*2
			if _, ok := seenSetDP[j][num]; !ok {
				parityDP[j] += parity
				seenSetDP[j][num] = struct{}{}
			}
			if parityDP[j] == 0 {
				output = max(output, (j - i + 1))
			}
			j++
		}
	}
	return output
}

/*
============================================================
3543. Maximum Weighted K-Edge Path
============================================================
Time Complexity: O(k * |E| * W) where |E| is edges count, W is max weight values tracked
Space Complexity: O(k * n * W) for the DP table
*/
func maxWeight(n int, edges [][]int, k int, t int) int {
	// Initialize 3D DP: dp[steps][node][weight] = reachable
	dp := make([][]map[int]bool, k+1)
	for step := range dp {
		dp[step] = make([]map[int]bool, n)
		for node := range dp[step] {
			dp[step][node] = make(map[int]bool)
		}
	}

	for node := 0; node < n; node++ {
		dp[0][node][0] = true
	}

	for step := 0; step < k; step++ {
		for _, edge := range edges {
			u, v, w := edge[0], edge[1], edge[2]
			for prevWeight := range dp[step][u] {
				newWeight := prevWeight + w
				if newWeight < t {
					dp[step+1][v][newWeight] = true
				}
			}
		}
	}

	output := -1
	for node := 0; node < n; node++ {
		for weight := range dp[k][node] {
			if weight > output {
				output = weight
			}
		}
	}

	return output
}

/*
============================================================
3759. Count Elements With at Least K Greater Values
============================================================
Time Complexity: O(n log n) - Sorting dominates, followed by single-pass grouping
Space Complexity: O(1) - In-place sorting with constant auxiliary space
*/
func countElements(nums []int, k int) int {
	output := 0
	slices.Sort(nums)
	i := 0
	for i < len(nums) {
		j := i + 1
		for j < len(nums) && nums[i] == nums[j] {
			j++
		}
		if (len(nums) - j) < k {
			break
		}
		output += j - i
		i = j
	}
	return output
}

/*
============================================================
1530. Number of Good Leaf Nodes Pairs
============================================================
Time Complexity: O(N × D²) where N = nodes, D = distance (effectively O(N) since D ≤ 10)
Space Complexity: O(N × D) for recursion stack and distance arrays (effectively O(N))
*/
var pairCount int

func countPairs1530(root *TreeNode, distance int) int {
	pairCount = 0
	countPairs2(root, distance)
	return pairCount
}

func countPairs2(root *TreeNode, distance int) []int {
	if root == nil {
		return []int{}
	}
	if root.Left == nil && root.Right == nil {
		return []int{1}
	}
	left, right := countPairs2(root.Left, distance), countPairs2(root.Right, distance)
	n, m := len(left), len(right)
	for i, v := range left {
		if (i + 1) >= distance {
			break
		}
		for j, w := range right {
			if (i + j + 2) > distance {
				break
			}
			pairCount += v * w
		}
	}
	output := make([]int, max(n, m)+1)
	for i, v := range left {
		output[i+1] += v
	}
	for i, v := range right {
		output[i+1] += v
	}
	return output
}

/*
============================================================
3021. Alice and Bob Playing Flower Game
============================================================
Time Complexity: O(1)
Space Complexity: O(1)
*/
func flowerGame(n int, m int) int64 {
	return int64(n) * int64(m) / 2
}

/*
============================================================
1717. Maximum Score From Removing Substrings
============================================================
Time Complexity: O(n)
Space Complexity: O(n)
*/
func maximumGain(s string, x int, y int) int {
	if x > y {
		return maximumGainSolve(s, x, y, 'a', 'b')
	} else {
		return maximumGainSolve(s, y, x, 'b', 'a')
	}
}

func maximumGainSolve(s string, x, y int, runeFirst, runeSecond rune) int {
	output := 0
	stackFirst := []rune{}
	for _, v := range s {
		if v == runeSecond && len(stackFirst) > 0 && stackFirst[len(stackFirst)-1] == runeFirst {
			output += x
			stackFirst = stackFirst[:len(stackFirst)-1]
		} else {
			stackFirst = append(stackFirst, v)
		}
	}
	stackSecond := []rune{}
	for _, v := range stackFirst {
		if v == runeFirst && len(stackSecond) > 0 && stackSecond[len(stackSecond)-1] == runeSecond {
			output += y
			stackSecond = stackSecond[:len(stackSecond)-1]
		} else {
			stackSecond = append(stackSecond, v)
		}
	}
	return output
}

/*
============================================================
3494. Find the Minimum Amount of Time to Brew Potions
============================================================
Time Complexity: O(n*m)
Space Complexity: O(n)
*/
func minTime(skill []int, mana []int) int64 {
	n, m := len(skill), len(mana)
	skillPrefix := make([]int64, n+1)
	for i := 0; i < n; i++ {
		skillPrefix[i+1] = skillPrefix[i] + int64(skill[i])
	}
	currentFinishTime := int64(mana[0]) * skillPrefix[n]
	for j := 1; j < m; j++ {
		maxGap := int64(0)
		for i := 0; i < n; i++ {
			prevLeaves := int64(mana[j-1]) * skillPrefix[i+1]
			currEnters := int64(mana[j]) * skillPrefix[i]
			gap := prevLeaves - currEnters
			if gap > maxGap {
				maxGap = gap
			}
		}
		currentFinishTime += maxGap
	}
	totalGap := int64(0)
	for j := 0; j < m-1; j++ {
		gap := int64(0)
		for i := 0; i < n; i++ {
			val := int64(mana[j])*skillPrefix[i+1] - int64(mana[j+1])*skillPrefix[i]
			if val > gap {
				gap = val
			}
		}
		totalGap += gap
	}
	lastPotionTime := int64(mana[m-1]) * skillPrefix[n]
	return totalGap + lastPotionTime
}

/*
============================================================
3112. Minimum Time to Visit Disappearing Nodes
============================================================
Time Complexity: O()
Space Complexity: O()
*/
type Item struct {
	node int
	time int
}

type PriorityQueue []*Item

func (pq PriorityQueue) Len() int { return len(pq) }
func (pq PriorityQueue) Less(i, j int) bool {
	return pq[i].time < pq[j].time
}
func (pq PriorityQueue) Swap(i, j int) {
	pq[i], pq[j] = pq[j], pq[i]
}
func (pq *PriorityQueue) Push(x any) {
	item := x.(*Item)
	*pq = append(*pq, item)
}
func (pq *PriorityQueue) Pop() any {
	old := *pq
	n := len(old)
	item := old[n-1]
	*pq = old[0 : n-1]
	return item
}

func minimumTime(n int, edges [][]int, disappear []int) []int {
	graph := make([][]struct{ to, weight int }, n)
	for _, edge := range edges {
		u, v, w := edge[0], edge[1], edge[2]
		graph[u] = append(graph[u], struct{ to, weight int }{v, w})
		graph[v] = append(graph[v], struct{ to, weight int }{u, w})
	}
	minTime := make([]int, n)
	for i := range minTime {
		minTime[i] = -1
	}
	minTime[0] = 0
	pq := &PriorityQueue{&Item{node: 0, time: 0}}
	heap.Init(pq)
	for pq.Len() > 0 {
		item := heap.Pop(pq).(*Item)
		u, time := item.node, item.time
		if time > minTime[u] && minTime[u] != -1 {
			continue
		}
		for _, edge := range graph[u] {
			v, w := edge.to, edge.weight
			newTime := time + w
			if newTime < disappear[v] {
				if minTime[v] == -1 || newTime < minTime[v] {
					minTime[v] = newTime
					heap.Push(pq, &Item{node: v, time: newTime})
				}
			}
		}
	}
	return minTime
}

/*
============================================================
2439. Minimize Maximum of Array
============================================================
Time Complexity: O(n)
Space Complexity: O(1)
*/
func minimizeArrayValue(nums []int) int {
	var sum int64
	output := 0
	for i, v := range nums {
		sum += int64(v)
		currentMin := sum / int64(i+1)
		if sum%int64(i+1) != 0 {
			currentMin++
		}
		if output < int(currentMin) {
			output = int(currentMin)
		}
	}
	return output
}

/*
============================================================
1472. Design Browser History
============================================================
Time Complexity: O(?)
Space Complexity: O(?)
*/
type Node struct {
	url  string
	prev *Node
	next *Node
}

type BrowserHistory struct {
	current *Node
}

func Constructor(homepage string) BrowserHistory {
	return BrowserHistory{
		current: &Node{
			url: homepage,
		},
	}
}

func (this *BrowserHistory) Visit(url string) {
	newNode := &Node{
		url:  url,
		prev: this.current,
		next: nil,
	}
	this.current.next = newNode
	this.current = newNode
}

func (this *BrowserHistory) Back(steps int) string {
	for this.current.prev != nil && steps > 0 {
		this.current = this.current.prev
		steps--
	}
	return this.current.url
}

func (this *BrowserHistory) Forward(steps int) string {
	for this.current.next != nil && steps > 0 {
		this.current = this.current.next
		steps--
	}
	return this.current.url
}

/*
============================================================
648. Replace Words
============================================================
Time Complexity: O(?)
Space Complexity: O(?)
*/
type Trie struct {
	eow      bool
	children map[rune]*Trie
}

func NewTrie() *Trie {
	return &Trie{
		eow:      false,
		children: make(map[rune]*Trie),
	}
}

func replaceWords(dictionary []string, sentence string) string {
	trieRoot := NewTrie()
	currentNode := trieRoot
	// Fill in the Trie
	for _, rootString := range dictionary {
		runes := []rune(rootString)
		currentNode = trieRoot
		for _, rune := range runes {
			nextNode, ok := currentNode.children[rune]
			if !ok {
				nextNode = NewTrie()
				currentNode.children[rune] = nextNode
			}
			currentNode = nextNode
		}
		currentNode.eow = true
	}
	words := strings.Fields(sentence)
	for i, word := range words {
		currentNode = trieRoot
		runes := []rune(word)
		for j, rune := range runes {
			nextNode, ok := currentNode.children[rune]
			if !ok {
				break
			}
			currentNode = nextNode
			if currentNode.eow {
				words[i] = string(runes[:j+1])
				break
			}
		}
	}
	return strings.Join(words, " ")
}

/*
============================================================
1529. Minimum Suffix Flips
============================================================
Time Complexity: O(n)
Space Complexity: O(1)
*/
func minFlips(target string) int {
	currentRune := '0'
	output := 0
	for _, rune := range target {
		if rune != currentRune {
			output++
		}
		currentRune = rune
	}
	return output
}

/*
============================================================
3557. Find Maximum Number of Non Intersecting Substrings
============================================================
Time Complexity: O(n)
Space Complexity: O(n)
*/
func maxSubstrings(word string) int {
	runes := []rune(word)
	n := len(runes)
	numChars := 26
	charIndices := make([][]int, numChars)
	dpSlice := make([]int, n+1)
	for i := n - 1; i >= 0; i-- {
		currentCharIndices := charIndices[(runes[i] - 'a')]
		for j := len(currentCharIndices) - 1; j >= 0; j-- {
			if (currentCharIndices[j] - i) < 3 {
				continue
			}
			currentBest := dpSlice[currentCharIndices[j]+1] + 1
			if dpSlice[i] < currentBest {
				dpSlice[i] = currentBest
			}
			break
		}
		if dpSlice[i] < dpSlice[i+1] {
			dpSlice[i] = dpSlice[i+1]
		}
		charIndices[(runes[i] - 'a')] = append(charIndices[(runes[i]-'a')], i)
	}
	return dpSlice[0]
}

/*
============================================================
3597. Partition String
============================================================
Time Complexity: O(n^2)
Space Complexity: O(n)
*/
func partitionString(s string) []string {
	runes := []rune(s)
	n, i := len(runes), 0
	seenSet := make(map[string]struct{})
	output := []string{}
	for i < n {
		j := i + 1
		for j <= n {
			currentSubstring := string(runes[i:j])
			if _, ok := seenSet[currentSubstring]; ok {
				j++
			} else {
				seenSet[currentSubstring] = struct{}{}
				output = append(output, currentSubstring)
				break
			}
		}
		i = j
	}
	return output
}

/*
============================================================
3675. Minimum Operations to Transform String
============================================================
Time Complexity: O(n)
Space Complexity: O(1)
*/
func minOperations(s string) int {
	numOperations := 0
	for _, rune := range s {
		currentCost := int(26-(rune-'a')) % 26
		if currentCost > numOperations {
			numOperations = currentCost
		}
	}
	return numOperations
}

/*
============================================================
Minimum Time to Complete Trips
============================================================
Time Complexity: O(?)
Space Complexity: O(?)
*/
func minimumTime2(time []int, totalTrips int) int64 {
	n := len(time)
	if n == 1 {
		return int64(time[0]) * int64(totalTrips)
	}
	sort.Ints(time)
	left, right := int64(time[0]), int64(time[0])*int64(totalTrips)
	for left < right {
		mid := left + (right-left)/2
		if findMaxTrips(mid, time) >= totalTrips {
			right = mid
		} else {
			left = mid + 1
		}
	}
	return right
}

func findMaxTrips(timeLimit int64, tripTimes []int) int {
	output := 0
	for i := 0; i < len(tripTimes); i++ {
		if int64(tripTimes[i]) > timeLimit {
			break
		}
		output += int(timeLimit) / tripTimes[i]
	}
	return output
}

/*
============================================================
Sum of Nodes with Even-Valued Grandparent
============================================================
Time Complexity: O(?)
Space Complexity: O(?)
*/
func sumEvenGrandparent(root *TreeNode) int {
	return sEG(1, 1, root)
}
func sEG(grandParent, parent int, root *TreeNode) int {
	if root == nil {
		return 0
	}
	if grandParent%2 == 0 {
		return root.Val + sEG(parent, root.Val, root.Left) + sEG(parent, root.Val, root.Right)
	} else {
		return sEG(parent, root.Val, root.Left) + sEG(parent, root.Val, root.Right)
	}
}

/*
============================================================
Count Subarrays with Score Less Than K
============================================================
Time Complexity: O(?)
Space Complexity: O(?)
*/
func countPartitions(nums []int, k int) int {
	n := len(nums)
	const mod = 1_000_000_007
	dp := make([]int, n+1)
	dp[n] = 1
	for i := n - 1; i >= 0; i-- {
		currentMax := nums[i]
		currentMin := nums[i]
		for j := i; j < n; j++ {
			if nums[j] > currentMax {
				currentMax = nums[j]
			}
			if nums[j] < currentMin {
				currentMin = nums[j]
			}
			if currentMax-currentMin > k {
				break
			}

			dp[i] = (dp[i] + dp[j+1]) % mod
		}
	}
	return dp[0]
}

/*
============================================================
Sum in a Matrix
============================================================
Time Complexity: O(?)
Space Complexity: O(?)
*/
func matrixSum(nums [][]int) int {
	for _, num := range nums {
		sort.Ints(num)
	}
	output := 0
	for i := 0; i < len(nums[0]); i++ {
		currentMax := -1
		for _, num := range nums {
			if num[i] > currentMax {
				currentMax = num[i]
			}
		}
		output += currentMax
	}
	return output
}

/*
============================================================
Find the Maximum Number of Marked Indices
============================================================
Time Complexity: O(?)
Space Complexity: O(?)
*/
func maxNumOfMarkedIndices(nums []int) int {
	sort.Ints(nums)
	n := len(nums)
	left := 0
	right := n / 2
	output := 0
	for left < n/2 && right < n {
		if nums[left]*2 <= nums[right] {
			output += 2
			left++
		}
		right++
	}
	return output
}

/*
============================================================
Most Common Word
============================================================
Time Complexity: O(?)
Space Complexity: O(?)
*/
func findCommonResponse(responses [][]string) string {
	hashMap := make(map[string]int)
	for _, stringArray := range responses {
		stringSet := make(map[string]struct{})
		for _, s := range stringArray {
			stringSet[s] = struct{}{}
		}
		for key, _ := range stringSet {
			hashMap[key]++
		}
	}
	output := ""
	currentMax := -1
	for key, value := range hashMap {
		if value > currentMax {
			output = key
			currentMax = value
		} else if value == currentMax && key < output {
			output = key
		}
	}
	return output
}

/*
============================================================
Remove Duplicate Letters
============================================================
Time Complexity: O(?)
Space Complexity: O(?)
*/
func removeDuplicateLetters(s string) string {
	const alphabetSize = 26
	lastIndex := make([]int, alphabetSize)
	for i, char := range s {
		lastIndex[char-'a'] = i
	}
	var stack []int
	seenSlice := make([]bool, alphabetSize)
	for i, char := range s {
		charIndex := int(char - 'a')
		if seenSlice[charIndex] {
			continue
		}
		for len(stack) > 0 {
			top := stack[len(stack)-1]
			if top <= charIndex || lastIndex[top] <= i {
				break
			}
			seenSlice[top] = false
			stack = stack[:len(stack)-1]
		}
		stack = append(stack, charIndex)
		seenSlice[charIndex] = true
	}
	output := make([]byte, len(stack))
	for i, charIndex := range stack {
		output[i] = byte('a' + charIndex)
	}
	return string(output)
}

/*
============================================================
Shortest Distance After Road Addition Queries
============================================================
Time Complexity: O(?)
Space Complexity: O(?)
*/
func shortestDistanceAfterQueries(n int, queries [][]int) []int {
	output := []int{}
	graph := make([][]int, n)
	distances := make([]int, n)
	for i := 0; i < n; i++ {
		distances[i] = i
		graph[i] = append(graph[i], i+1)
	}
	for _, query := range queries {
		updateDistanceGraph(query, distances, graph)
		output = append(output, distances[n-1])
	}
	return output
}

func updateDistanceGraph(query, distances []int, graph [][]int) {
	from := query[0]
	to := query[1]
	if from+1 == to {
		return
	}
	graph[from] = append(graph[from], to)
	queue := []int{0}
	for len(queue) > 0 {
		currentNode := queue[0]
		queue = queue[1:]
		if currentNode == len(distances)-1 {
			continue
		}
		for _, nextNode := range graph[currentNode] {
			if distances[currentNode]+1 > distances[nextNode] {
				continue
			}
			distances[nextNode] = distances[currentNode] + 1
			queue = append(queue, nextNode)
		}
	}
}

/*
============================================================
Maximum Product of Word Lengths
============================================================
Time Complexity: O(?)
Space Complexity: O(?)
*/
func maxProduct(words []string) int {
	output := 0
	n := len(words)
	bitMasks := make([]int, len(words))
	for i, word := range words {
		for _, char := range word {
			charValue := int(char - 'a')
			bitMasks[i] = bitMasks[i] | (1 << charValue)
		}
	}
	for i := 0; i < n; i++ {
		for j := i + 1; j < n; j++ {
			if bitMasks[i]&bitMasks[j] == 0 && len(words[i])*len(words[j]) > output {
				output = len(words[i]) * len(words[j])
			}
		}
	}
	return output
}

/*
============================================================
Rotting Oranges
============================================================
Time Complexity: O(?)
Space Complexity: O(?)
*/
func orangesRotting(grid [][]int) int {
	queue := [][]int{}
	freshCount := 0
	yMax, xMax := len(grid), len(grid[0])
	for y, xArray := range grid {
		for x, value := range xArray {
			switch value {
			case 1:
				freshCount++
			case 2:
				queue = append(queue, []int{y, x})
			}
		}
	}

	minutes := 0
	directions := [][]int{{0, 1}, {0, -1}, {1, 0}, {-1, 0}}

	for len(queue) > 0 && freshCount > 0 {
		minutes++
		levelSize := len(queue)
		for i := 0; i < levelSize; i++ {
			rotten := queue[0]
			queue = queue[1:]

			for _, dir := range directions {
				y, x := rotten[0]+dir[0], rotten[1]+dir[1]

				if y >= 0 && y < yMax && x >= 0 && x < xMax && grid[y][x] == 1 {
					grid[y][x] = 2
					freshCount--
					queue = append(queue, []int{y, x})
				}
			}
		}
	}

	if freshCount == 0 {
		return minutes
	}
	return -1
}

/*
============================================================
Remove Adjacent Almost-Equal Characters
============================================================
Time Complexity: O(?)
Space Complexity: O(?)
*/
func resultingString(s string) string {
	stack := []byte{}
	for _, char := range s {
		charIndex := byte(char)
		if len(stack) > 0 {
			top := stack[len(stack)-1]
			difference := int(charIndex) - int(top)
			if difference == 1 || difference == -1 || difference == 25 || difference == -25 {
				stack = stack[:len(stack)-1]
			} else {
				stack = append(stack, charIndex)
			}
		} else {
			stack = append(stack, charIndex)
		}
	}
	return string(stack)
}
