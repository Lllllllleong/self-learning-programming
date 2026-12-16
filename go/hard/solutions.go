package hard

import (
	"cmp"
	"strings"

	// "iter"
	"math"

	// "iter"
	// "math"
	"slices"
	// "sync"
)

/*
============================================================

============================================================
Time Complexity: O()
Space Complexity: O()
*/

/*
============================================================
862. Shortest Subarray with Sum at Least K
============================================================
Time Complexity: O(n)
Space Complexity: O(n)
*/
func shortestSubarray(nums []int, k int) int {
	prefixSum := []int{0}
	prefixSum = append(prefixSum, nums...)
	for i := range prefixSum {
		if i == 0 {
			continue
		}
		prefixSum[i] += prefixSum[i-1]
	}

	output := math.MaxInt
	dq := []int{}

	for i, v := range nums {
		if v > 0 {
			dq = append(dq, i)
		} else {
			for len(dq) > 0 && (prefixSum[i+1] - prefixSum[dq[len(dq)-1]]) <= 0 {
				dq = dq[:len(dq)-1]
			}
		}

		for len(dq) > 0 && (prefixSum[i+1] - prefixSum[dq[0]]) >= k {
			output = min(output, i - dq[0] + 1)
			dq = dq[1:]
		}
	}

	if output == math.MaxInt {
		output = -1
	}

	return output
}

/*
============================================================
924. Minimize Malware Spread
============================================================
Time Complexity: O(n^2)
Space Complexity: O(n)
*/
func minMalwareSpread(graph [][]int, initial []int) int {
	n := len(graph)
	isIsolated, parentSlice := make([]bool, n), make([]int, n)
	for i := range parentSlice {
		parentSlice[i] = -1
	}

	for _, startNode := range initial {
		if parentSlice[startNode] != -1 {
			isIsolated[startNode] = false
			isIsolated[parentSlice[startNode]] = false
			continue
		}

		isIsolated[startNode] = true
		seen := make([]bool, n)
		seen[startNode] = true
		queue := []int{startNode}

		for len(queue) > 0 {
			currentNode := queue[0]
			queue = queue[1:]

			parentSlice[currentNode] = startNode
			
			for i, v := range graph[currentNode] {
				if v == 1 && !seen[i] {
					queue = append(queue, i)
					seen[i] = true
				}
			}
		}
	}

	output, maxSpread := 0, -1
	
	for _, v := range initial {
		spreadCount := 0
		for _, w := range parentSlice {
			if w == v {
				spreadCount++
			}
		}

		if !isIsolated[v] {
			spreadCount = 0
		}

		if spreadCount > maxSpread || (spreadCount == maxSpread && v < output) {
			output = v
			maxSpread = spreadCount
		}
	}

	return output
}

/*
============================================================
882. Reachable Nodes In Subdivided Graph
============================================================
Time Complexity: O(n^2 + m), where m = len(edges)
Space Complexity: O(n + m)
*/
func reachableNodes(edges [][]int, maxMoves int, n int) int {
	graph := make([][][]int, n)
	for _, edge := range edges {
		u, v, w := edge[0], edge[1], edge[2]+1
		graph[u] = append(graph[u], []int{v, w})
		graph[v] = append(graph[v], []int{u, w})
	}

	minSteps := make([]int, n)
	for i := range minSteps {
		minSteps[i] = math.MaxInt
	}
	minSteps[0] = 0

	visited := make([]bool, n)

	for {
		u := -1
		for i, t := range minSteps {
			if !visited[i] && t <= maxMoves && (u == -1 || t < minSteps[u]) {
				u = i
			}
		}
		if u == -1 {
			break
		}
		visited[u] = true
		for _, edge := range graph[u] {
			v, w := edge[0], edge[1]
			minSteps[v] = min(minSteps[v], minSteps[u]+w)
		}
	}

	reachable := 0

	for _, edge := range edges {
		u, v, w := edge[0], edge[1], edge[2]
		uSteps := max(0, maxMoves-minSteps[u])
		vSteps := max(0, maxMoves-minSteps[v])
		reachable += min(uSteps+vSteps, w)
	}
	for _, steps := range minSteps {
		if steps <= maxMoves {
			reachable++
		}
	}

	return reachable
}

/*
============================================================
1425. Constrained Subsequence Sum
============================================================
Time Complexity: O(n)
Space Complexity: O(n)
*/
func constrainedSubsetSum(nums []int, k int) int {
	dp := make([]int, len(nums))
	dq := []int{}
	output := math.MinInt

	for i, v := range nums {
		if len(dq) > 0 && dq[0] < i-k {
			dq = dq[1:]
		}

		best := 0
		if len(dq) > 0 {
			best = max(0, dp[dq[0]])
		}
		dp[i] = v + best
		output = max(output, dp[i])

		for len(dq) > 0 && dp[dq[len(dq)-1]] <= dp[i] {
			dq = dq[:len(dq)-1]
		}
		dq = append(dq, i)
	}

	return output
}

/*
============================================================
2945. Find Maximum Non-decreasing Array Length
============================================================
Time Complexity: O(n)
Space Complexity: O(n)
*/
func findMaximumLength(nums []int) int {
	n := len(nums)
	prefix := make([]int, n+1)
	for i, num := range nums {
		prefix[i+1] = prefix[i] + num
	}
	dp := make([]int, n+1)
	last := make([]int, n+1)
	key := func(j int) int { return prefix[j] + last[j] }
	queue := []int{0}

	for i := 1; i <= n; i++ {
		for len(queue) > 1 && key(queue[1]) <= prefix[i] {
			queue = queue[1:]
		}

		j := queue[0]
		dp[i] = dp[j] + 1
		last[i] = prefix[i] - prefix[j]

		for len(queue) > 0 && key(queue[len(queue)-1]) >= key(i) {
			queue = queue[:len(queue)-1]
		}

		queue = append(queue, i)
	}
	return dp[n]
}

/*
============================================================
1713. Minimum Operations to Make a Subsequence
============================================================
Time Complexity: O(n + k log k)
Space Complexity: O(n + k)
*/
func minOperations(target []int, arr []int) int {
	n := len(target)
	m := make(map[int]int, n)
	for i, v := range target {
		m[v] = i + 1
	}

	lisSlice := []int{}
	for _, v := range arr {
		position := m[v]
		if position == 0 {
			continue
		}
		i, _ := slices.BinarySearch(lisSlice, position)
		if i == len(lisSlice) {
			lisSlice = append(lisSlice, position)
		} else {
			lisSlice[i] = position
		}
	}

	return n - len(lisSlice)
}

/*
============================================================
960. Delete Columns to Make Sorted III
============================================================
Time Complexity: O(mn^2)
Space Complexity: O(n)
*/
func minDeletionSize(strs []string) int {
	n := len(strs[0])
	dp := make([]int, n)
	output := n

	for j := n - 1; j >= 0; j-- {
		dp[j] = n - 1 - j
		for i := j + 1; i < n; i++ {
			ok := true
			for _, s := range strs {
				if s[j] > s[i] {
					ok = false
					break
				}
			}
			if ok {
				dp[j] = min(dp[j], dp[i]+i-j-1)
			}
		}
		output = min(output, j+dp[j])
	}
	return output
}

/*
============================================================
517. Super Washing Machines
============================================================
Time Complexity: O(n)
Space Complexity: O(n)
*/
func findMinMoves(machines []int) int {
	M, n := 0, len(machines)
	for _, m := range machines {
		M += m
	}
	if M%n != 0 {
		return -1
	}

	output, target, currentSum := 0, M/n, 0

	for i := n - 1; i >= 0; i-- {
		counter := n - i
		currentNeed := counter * target
		currentSum += machines[i]
		currentRequired := currentNeed - currentSum

		if abs(currentRequired) > output {
			output = abs(currentRequired)
		}

		if machines[i]-target > output {
			output = machines[i] - target
		}
	}

	return output
}

func abs(x int) int {
	if x < 0 {
		return -x
	}
	return x
}

/*
============================================================
780. Reaching Points
============================================================
Time Complexity: O()
Space Complexity: O()
*/
func reachingPoints(sx int, sy int, tx int, ty int) bool {
	for tx >= sx && ty >= sy {
		if tx == sx && ty == sy {
			return true
		}
		if tx == ty {
			return false
		}
		if tx > ty {
			if ty == sy {
				return (tx-sx)%ty == 0
			}
			tx %= ty
		} else {
			if tx == sx {
				return (ty-sy)%tx == 0
			}
			ty %= tx
		}
	}
	return false
}

/*
============================================================
546. Remove Boxes
============================================================
Time Complexity: O(n^4)
Space Complexity: O(n^3)
*/
func removeBoxes(boxes []int) int {
	n := len(boxes)
	if n == 0 {
		return 0
	}
	dp := make([][][]int, n)
	for i := range dp {
		dp[i] = make([][]int, n)
		for j := range dp[i] {
			dp[i][j] = make([]int, n+1)
		}
	}
	for length := 1; length <= n; length++ {
		for i := 0; i+length <= n; i++ {
			j := i + length - 1
			for k := 0; k < n; k++ {
				best := (k + 1) * (k + 1)
				if i+1 <= j {
					best += dp[i+1][j][0]
				}
				for m := i + 1; m <= j; m++ {
					if boxes[m] == boxes[i] {
						left := 0
						if i+1 <= m-1 {
							left = dp[i+1][m-1][0]
						}
						best = max(best, left+dp[m][j][k+1])
					}
				}
				dp[i][j][k] = best
			}
		}
	}
	return dp[0][n-1][0]
}

/*
============================================================
2251. Number of Flowers in Full Bloom
============================================================
Time Complexity: O(n log n + m log m) — sorting flowers and people; inner shrink loops are O(n) total
Space Complexity: O(n + m) — bloom/wilt arrays + sorted people copy + result map
*/
func fullBloomFlowers(flowers [][]int, people []int) []int {
	bloomTimes, wiltTimes := []int{}, []int{}
	for _, flower := range flowers {
		bloomTimes = append(bloomTimes, flower[0])
		wiltTimes = append(wiltTimes, flower[1])
	}
	slices.Sort(bloomTimes)
	slices.Sort(wiltTimes)

	outputMap := make(map[int]int)

	times := make([]int, len(people))
	copy(times, people)
	slices.Sort(times)

	for _, time := range times {
		if _, ok := outputMap[time]; ok {
			continue
		} else {
			for len(bloomTimes) > 0 && bloomTimes[0] <= time {
				bloomTimes = bloomTimes[1:]
			}
			for len(wiltTimes) > 0 && wiltTimes[0] < time {
				wiltTimes = wiltTimes[1:]
			}
			outputMap[time] = len(wiltTimes) - len(bloomTimes)
		}
	}

	for i, p := range people {
		people[i] = outputMap[p]
	}

	return people
}

/*
============================================================
2551. Put Marbles in Bags
============================================================
Time Complexity: O(n log n)
Space Complexity: O(n)
*/
func putMarbles(weights []int, k int) int64 {
	n := len(weights)
	endpointSums := []int{}
	maxScore := weights[0] + weights[n-1]
	minScore := maxScore
	for i, v := range weights {
		if i == 0 {
			continue
		}
		endpointSums = append(endpointSums, v+weights[i-1])
	}
	slices.Sort(endpointSums)
	for i := 0; i < k-1; i++ {
		minScore += endpointSums[i]
		maxScore += endpointSums[len(endpointSums)-1-i]
	}
	return int64(maxScore - minScore)
}

/*
============================================================
2585. Number of Ways to Earn Points
============================================================
Time Complexity: O(n * target * c) where n is len(types), c is average count
Space Complexity: O(target)
*/
func waysToReachTarget(target int, types [][]int) int {
	const MOD = 1_000_000_007
	dp := make([]int, target+1)
	dp[0] = 1
	for _, question := range types {
		count, marks := question[0], question[1]
		for i := target - marks; i >= 0; i-- {
			if dp[i] == 0 {
				continue
			}
			for j := 1; j <= count; j++ {
				if i+(j*marks) > target {
					break
				}
				dp[i+(j*marks)] = (dp[i+(j*marks)] + dp[i]) % MOD
			}
		}
	}
	return dp[target]
}

/*
============================================================
1665. Minimum Initial Energy to Finish Tasks
============================================================
Time Complexity: O(n log n)
Space Complexity: O(1)
*/
func minimumEffort(tasks [][]int) int {
	energyCurrent, energyRequired := 0, 0
	// Sort by theorethical "wastage"
	slices.SortFunc(tasks, func(a, b []int) int {
		return cmp.Compare(b[1]-b[0], a[1]-a[0])
	})
	for _, task := range tasks {
		cost, required := task[0], task[1]
		if required > energyCurrent {
			energyRequired += required - energyCurrent
			energyCurrent = required
		}
		energyCurrent -= cost
	}
	return energyRequired
}

/*
============================================================
2106. Maximum Fruits Harvested After at Most K Steps
============================================================
Time Complexity: O(n + k)
Space Complexity: O(n)
*/
func maxTotalFruits(fruits [][]int, startPos int, k int) int {
	fruitMap := make(map[int]int)
	for _, fruit := range fruits {
		fruitMap[fruit[0]] += fruit[1]
	}
	output, windowSum, left, right := 0, 0, startPos-k, startPos
	for i := left; i <= right; i++ {
		windowSum += fruitMap[i]
	}
	output = max(output, windowSum)
	for right < startPos+k {
		right++
		windowSum += fruitMap[right]
		leftRange, rightRange := startPos-left, right-startPos
		for min(leftRange*2+rightRange, leftRange+rightRange*2) > k {
			windowSum -= fruitMap[left]
			left++
			leftRange--
		}
		output = max(output, windowSum)
	}
	return output
}

/*
============================================================
472. Concatenated Words
============================================================
Time Complexity: O(n log n + n * L^2) where n = number of words, L = max word length
Space Complexity: O(n * L)
*/
type TrieNode struct {
	child [26]*TrieNode
	eow   bool
}

func (tn *TrieNode) Insert(runes []rune, i int) {
	if i == len(runes) {
		tn.eow = true
		return
	}
	charIndex := runes[i] - 'a'
	if tn.child[charIndex] == nil {
		tn.child[charIndex] = &TrieNode{}
	}
	tn.child[charIndex].Insert(runes, i+1)
}

func (tn *TrieNode) ConcatSearch(runes []rune, i int) bool {
	return tn.concatSearchHelper(runes, i, tn)
}

func (tn *TrieNode) concatSearchHelper(runes []rune, i int, root *TrieNode) bool {
	if i == len(runes) {
		return tn.eow
	}
	charIndex := runes[i] - 'a'
	var contSearch bool
	var splitSearch bool
	if tn.child[charIndex] != nil {
		contSearch = tn.child[charIndex].concatSearchHelper(runes, i+1, root)
	}
	if tn.eow {
		splitSearch = root.concatSearchHelper(runes, i, root)
	}
	return contSearch || splitSearch
}

func findAllConcatenatedWordsInADict(words []string) []string {
	slices.SortFunc(words, func(a, b string) int {
		return cmp.Or(cmp.Compare(len(a), len(b)), cmp.Compare(a, b))
	})
	output := []string{}
	tnRoot := &TrieNode{}
	for _, word := range words {
		runes := []rune(word)
		flag := tnRoot.ConcatSearch(runes, 0)
		if flag {
			output = append(output, word)
		} else {
			tnRoot.Insert(runes, 0)
		}
	}
	return output
}

/*
============================================================
1092. Shortest Common Supersequence
============================================================
Time Complexity: O(n×m) where n = len(str1), m = len(str2)
Space Complexity: O(n×m) for DP table
*/
func shortestCommonSupersequence(str1 string, str2 string) string {
	n, m := len(str1), len(str2)
	dp := make([][]int, n+1)
	for i := range dp {
		dp[i] = make([]int, m+1)
	}
	for i := 0; i <= n; i++ {
		dp[i][m] = n - i
	}
	for j := 0; j <= m; j++ {
		dp[n][j] = m - j
	}
	for i := n - 1; i >= 0; i-- {
		for j := m - 1; j >= 0; j-- {
			if str1[i] == str2[j] {
				dp[i][j] = dp[i+1][j+1] + 1
			} else {
				dp[i][j] = min(dp[i+1][j], dp[i][j+1]) + 1
			}
		}
	}
	var sb strings.Builder
	i, j := 0, 0
	for i < n || j < m {
		if i >= n {
			sb.WriteByte(str2[j])
			j++
		} else if j >= m {
			sb.WriteByte(str1[i])
			i++
		} else if str1[i] == str2[j] {
			sb.WriteByte(str1[i])
			i++
			j++
		} else if dp[i+1][j] < dp[i][j+1] {
			sb.WriteByte(str1[i])
			i++
		} else {
			sb.WriteByte(str2[j])
			j++
		}
	}
	return sb.String()
}

/*
============================================================
2977. Minimum Cost to Convert String II
============================================================
Time Complexity: O(m³ + n×L×s) where m = number of unique strings in original+changed,

	n = len(source), L = number of unique string lengths, s = max string length

Space Complexity: O(m² + n) for cost map and DP array
*/
func minimumCost(source string, target string, original []string, changed []string, cost []int) int64 {
	costMap := make(map[string]map[string]int64)
	setCost := func(from, to string, c int64) {
		if costMap[from] == nil {
			costMap[from] = make(map[string]int64)
		}
		if existing, exists := costMap[from][to]; !exists || c < existing {
			costMap[from][to] = c
		}
	}
	for i := range original {
		setCost(original[i], changed[i], int64(cost[i]))
	}
	allStrings := []string{}
	stringSet := make(map[string]struct{})
	for _, s := range original {
		if _, exists := stringSet[s]; !exists {
			stringSet[s] = struct{}{}
			allStrings = append(allStrings, s)
		}
	}
	for _, s := range changed {
		if _, exists := stringSet[s]; !exists {
			stringSet[s] = struct{}{}
			allStrings = append(allStrings, s)
		}
	}
	stringLengthSet := make(map[int]struct{})
	for _, v := range allStrings {
		stringLengthSet[len(v)] = struct{}{}
	}
	stringLengths := make([]int, 0, len(stringLengthSet))
	for k := range stringLengthSet {
		stringLengths = append(stringLengths, k)
	}
	slices.Sort(stringLengths)
	for _, k := range allStrings {
		for _, i := range allStrings {
			if i == k || costMap[i] == nil {
				continue
			}
			costIK, hasIK := costMap[i][k]
			if !hasIK {
				continue
			}

			for _, j := range allStrings {
				if i == j || j == k || costMap[k] == nil {
					continue
				}
				costKJ, hasKJ := costMap[k][j]
				if !hasKJ {
					continue
				}

				newCost := costIK + costKJ
				existingCost, hasIJ := costMap[i][j]
				if !hasIJ || newCost < existingCost {
					setCost(i, j, newCost)
				}
			}
		}
	}
	getCost := func(from, to string) int64 {
		if from == to {
			return 0
		}
		if costMap[from] == nil {
			return math.MaxInt64
		}
		if c, exists := costMap[from][to]; exists {
			return c
		}
		return math.MaxInt64
	}
	n := len(source)
	dp := make([]int64, n+1)
	for i := range dp {
		dp[i] = math.MaxInt64
	}
	dp[0] = 0
	for i := 0; i < n; i++ {
		if dp[i] == math.MaxInt64 || dp[i] >= dp[n] {
			continue
		}
		if source[i] == target[i] {
			dp[i+1] = min(dp[i+1], dp[i])
		}
		for _, length := range stringLengths {
			if i+length >= n+1 {
				break
			}
			srcSubstr := source[i : i+length]
			tgtSubstr := target[i : i+length]
			transformCost := getCost(srcSubstr, tgtSubstr)
			if transformCost != math.MaxInt64 {
				dp[i+length] = min(dp[i+length], dp[i]+transformCost)
			}
		}
	}
	if dp[n] == math.MaxInt64 {
		return -1
	}
	return dp[n]
}

/*
============================================================
1411. Number of Ways to Paint N × 3 Grid
============================================================
Time Complexity: O(n)
Space Complexity: O(1)
*/
func numOfWays(n int) int {
	const Mod = 1_000_000_007
	aba, abc := 6, 6
	for i := 1; i < n; i++ {
		newAba := (3*aba + 2*abc) % Mod
		newAbc := (2*aba + 2*abc) % Mod
		aba, abc = newAba, newAbc
	}
	return (aba + abc) % Mod
}

/*
============================================================
84. Largest Rectangle in Histogram
============================================================
Time Complexity: O(n)
Space Complexity: O(n)
*/
func largestRectangleArea(heights []int) int {
	heights = append(heights, 0)
	stack := []int{}
	maxArea := 0
	for i, h := range heights {
		for len(stack) > 0 && heights[stack[len(stack)-1]] >= h {
			height := heights[stack[len(stack)-1]]
			stack = stack[:len(stack)-1]
			width := 0
			if len(stack) == 0 {
				width = i
			} else {
				width = i - stack[len(stack)-1] - 1
			}
			maxArea = max(maxArea, height*width)
		}
		stack = append(stack, i)
	}
	return maxArea
}

/*
============================================================
1520. Maximum Number of Non-Overlapping Substrings
============================================================
Time Complexity: O(n)
Space Complexity: O(1)
*/
func maxNumOfSubstrings(s string) []string {
	n := len(s)
	firstSeen := make([]int, 26)
	lastSeen := make([]int, 26)
	for i := range firstSeen {
		firstSeen[i] = -1
	}
	for i := 0; i < n; i++ {
		charIndex := s[i] - 'a'
		if firstSeen[charIndex] == -1 {
			firstSeen[charIndex] = i
		}
		lastSeen[charIndex] = i
	}
	intervals := [][]int{}
	for i := 0; i < 26; i++ {
		if firstSeen[i] == -1 {
			continue
		}
		leftBound, rightBound := firstSeen[i], lastSeen[i]
		isValid := true
		for j := leftBound; j <= rightBound; j++ {
			charIndex := s[j] - 'a'
			if firstSeen[charIndex] < leftBound {
				isValid = false
				break
			}
			if lastSeen[charIndex] > rightBound {
				rightBound = lastSeen[charIndex]
			}
		}
		if isValid {
			intervals = append(intervals, []int{leftBound, rightBound})
		}
	}
	slices.SortFunc(intervals, func(a, b []int) int {
		return cmp.Compare(a[1], b[1])
	})
	output := []string{}
	previousEnd := -1
	for _, interval := range intervals {
		leftBound, rightBound := interval[0], interval[1]
		if leftBound > previousEnd {
			output = append(output, s[leftBound:rightBound+1])
			previousEnd = rightBound
		}
	}
	return output
}

/*
============================================================
2045. Second Minimum Time to Reach Destination
============================================================
Time Complexity: O(V + E) where V is number of nodes, E is number of edges
Space Complexity: O(V + E)
*/
type pair struct {
	node, time int
}

func secondMinimum(n int, edges [][]int, time int, change int) int {
	adj := make([][]int, n+1)
	for _, e := range edges {
		u, v := e[0], e[1]
		adj[u] = append(adj[u], v)
		adj[v] = append(adj[v], u)
	}
	dist1 := make([]int, n+1)
	dist2 := make([]int, n+1)
	for i := range dist1 {
		dist1[i], dist2[i] = -1, -1
	}
	queue := make([]pair, 0, n*2)
	queue = append(queue, pair{1, 0})
	dist1[1] = 0
	head := 0
	for head < len(queue) {
		curr := queue[head]
		head++

		// Traffic light calculation
		nextTime := curr.time
		if (nextTime/change)%2 == 1 {
			nextTime = change*((nextTime/change)+1) + time
		} else {
			nextTime += time
		}

		for _, neighbor := range adj[curr.node] {
			if dist1[neighbor] == -1 {
				dist1[neighbor] = nextTime
				queue = append(queue, pair{neighbor, nextTime})
			} else if dist2[neighbor] == -1 && dist1[neighbor] < nextTime {
				if neighbor == n {
					return nextTime
				}
				dist2[neighbor] = nextTime
				queue = append(queue, pair{neighbor, nextTime})
			}
		}
	}
	return 0
}

/*
============================================================
1955. Count Number of Special Subsequences
============================================================
Time Complexity: O(n)
Space Complexity: O(1)
*/
func countSpecialSubsequences(nums []int) int {
	const M = 1_000_000_007
	dpSlice := make([]int, 3)
	for _, v := range nums {
		dpSlice[v] = (dpSlice[v] * 2) % M
		if v > 0 {
			dpSlice[v] += dpSlice[v-1]
			dpSlice[v] %= M
		} else {
			dpSlice[v]++
			dpSlice[v] %= M
		}
	}
	return dpSlice[2]
}

/*
============================================================
1473. Paint House III
============================================================
Time Complexity: O(m * target * n^2)
Space Complexity: O(target * n)
*/
func minCost(houses []int, cost [][]int, m int, n int, target int) int {
	baseState := make([][]int, target+1)
	baseState[0] = make([]int, n)
	for i := 1; i < len(baseState); i++ {
		baseState[i] = make([]int, n)
		for j := range baseState[i] {
			baseState[i][j] = math.MaxInt32
		}
	}
	dpState := copy2DSlice(baseState)
	for h, house := range houses {
		if house != 0 {
			currentColour := house - 1
			currentState := copy2DSlice(baseState)
			for i := target; i > 0; i-- {
				for j := 0; j < n; j++ {
					if j == currentColour {
						currentState[i][currentColour] = min(currentState[i][currentColour], dpState[i][j])
						if i == 1 {
							currentState[i][currentColour] = min(currentState[i][currentColour], dpState[i-1][j])
						}

					} else {
						currentState[i][currentColour] = min(currentState[i][currentColour], dpState[i-1][j])
					}
				}
			}
			dpState = currentState
		} else {
			for i := target; i > 0; i-- {
				for j := 0; j < n; j++ {
					if dpState[i][j] != math.MaxInt32 {
						dpState[i][j] += cost[h][j]
					}
					for k := 0; k < n; k++ {
						if j == k {
							if i == 1 && dpState[i-1][k] != math.MaxInt32 {
								dpState[i][j] = min(dpState[i][j], dpState[i-1][k]+cost[h][j])
							}
							continue
						}

						if dpState[i-1][k] != math.MaxInt32 {
							dpState[i][j] = min(dpState[i][j], dpState[i-1][k]+cost[h][j])
						}
					}
				}
			}
		}
		if h == 0 {
			for i := range dpState[0] {
				dpState[0][i] = math.MaxInt32
				baseState[0][i] = math.MaxInt32
			}
		}
	}
	output := math.MaxInt32
	for _, v := range dpState[target] {
		output = min(output, v)
	}
	if output == math.MaxInt32 {
		output = -1
	}
	return output
}

func copy2DSlice(src [][]int) [][]int {
	dst := make([][]int, len(src))
	for i := range src {
		dst[i] = make([]int, len(src[i]))
		copy(dst[i], src[i])
	}
	return dst
}

/*
============================================================
992. Subarrays with K Different Integers
============================================================
Time Complexity: O(n)
Space Complexity: O(n)
*/
func subarraysWithKDistinct(nums []int, k int) int {
	return subarraysWithAtMostKDistinct(nums, k) - subarraysWithAtMostKDistinct(nums, k-1)
}

func subarraysWithAtMostKDistinct(nums []int, k int) int {
	count := make(map[int]int)
	left := 0
	output := 0

	for right, num := range nums {
		count[num]++
		for len(count) > k {
			count[nums[left]]--
			if count[nums[left]] == 0 {
				delete(count, nums[left])
			}
			left++
		}
		output += right - left + 1
	}
	return output
}

/*
============================================================
2449. Minimum Number of Operations to Make Arrays Similar
============================================================
Time Complexity: O()
Space Complexity: O()
*/
func makeSimilar(nums []int, target []int) int64 {
	var output int64
	cache := make([][]int, 4)
	for i := range cache {
		cache[i] = []int{}
	}
	for i := range nums {
		cache[nums[i]%2] = append(cache[nums[i]%2], nums[i])
		cache[2+target[i]%2] = append(cache[2+target[i]%2], target[i])
	}
	for i := range cache {
		slices.Sort(cache[i])
	}
	for i := range 2 {
		for j := range cache[i] {
			num, tar := cache[i][j], cache[2+i][j]
			if tar > num {
				ops := (tar - num) / 2
				output += int64(ops)
			}
		}
	}
	return output
}

/*
============================================================
2366. Minimum Replacements to Sort the Array
============================================================
Time Complexity: O(n)
Space Complexity: O(1)
*/
func minimumReplacement(nums []int) int64 {
	var output int64 = 0
	n := len(nums)
	prior := nums[len(nums)-1]
	for i := n - 2; i >= 0; i-- {
		num := nums[i]
		if num > prior {
			k := (num + prior - 1) / prior
			output += int64(k - 1)
			prior = num / k
		} else {
			prior = num
		}
	}
	return output
}

/*
============================================================
3414. Maximum Score of Non-overlapping Intervals
============================================================
Time Complexity: O(n log n)
Space Complexity: O(n)
*/
const kSize = 5

type Endpoint struct {
	maxScores       [kSize]int
	intervalIndices [kSize][]int
}

func shouldUpdate(currScore, newScore int, currIndices, newIndices []int) bool {
	if newScore > currScore {
		return true
	}
	return newScore == currScore && slices.Compare(newIndices, currIndices) < 0
}

func mergeEndpoints(src, dest *Endpoint) {
	for i := 0; i < kSize; i++ {
		if shouldUpdate(dest.maxScores[i], src.maxScores[i], dest.intervalIndices[i], src.intervalIndices[i]) {
			dest.maxScores[i] = src.maxScores[i]
			dest.intervalIndices[i] = slices.Clone(src.intervalIndices[i])
		}
	}
}

func maximumWeight(intervals [][]int) []int {
	uniqueEnds := make(map[int]struct{})
	for i, interval := range intervals {
		uniqueEnds[interval[1]] = struct{}{}
		intervals[i] = append(intervals[i], i)
	}
	sortedEnds := []int{}
	for k := range uniqueEnds {
		sortedEnds = append(sortedEnds, k)
	}
	slices.Sort(sortedEnds)
	epMap := make(map[int]*Endpoint, len(sortedEnds))
	for _, ep := range sortedEnds {
		epMap[ep] = &Endpoint{}
	}
	slices.SortFunc(intervals, func(a, b []int) int {
		return cmp.Or(
			cmp.Compare(a[0], b[0]),
			cmp.Compare(a[1], b[1]),
			cmp.Compare(a[3], b[3]),
		)
	})
	currentEP := &Endpoint{}
	epIdx := 0
	for _, interval := range intervals {
		start, end, value, index := interval[0], interval[1], interval[2], interval[3]
		for epIdx < len(sortedEnds) && sortedEnds[epIdx] < start {
			mergeEndpoints(epMap[sortedEnds[epIdx]], currentEP)
			epIdx++
		}
		targetEP := epMap[end]
		for k := kSize - 1; k > 0; k-- {
			prevScore := currentEP.maxScores[k-1]
			potentialScore := prevScore + value
			if k > 1 && currentEP.intervalIndices[k-1] == nil && prevScore == 0 {
				continue
			}
			newChain := make([]int, len(currentEP.intervalIndices[k-1])+1)
			copy(newChain, currentEP.intervalIndices[k-1])
			newChain[len(newChain)-1] = index
			slices.Sort(newChain)

			if shouldUpdate(targetEP.maxScores[k], potentialScore, targetEP.intervalIndices[k], newChain) {
				targetEP.maxScores[k] = potentialScore
				targetEP.intervalIndices[k] = newChain
			}
		}
	}
	for epIdx < len(sortedEnds) {
		mergeEndpoints(epMap[sortedEnds[epIdx]], currentEP)
		epIdx++
	}
	maxScore := -1
	var output []int
	for i, v := range currentEP.maxScores {
		if shouldUpdate(maxScore, v, output, currentEP.intervalIndices[i]) {
			maxScore = v
			output = currentEP.intervalIndices[i]
		}
	}

	return output
}
