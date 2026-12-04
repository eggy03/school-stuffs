package io.github.eggy03.algorithms.search;

import lombok.NonNull;
import lombok.extern.slf4j.Slf4j;
import org.jetbrains.annotations.Contract;
import org.jetbrains.annotations.NotNull;
import org.jetbrains.annotations.Nullable;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.concurrent.ThreadLocalRandom;

record PartitionData(
        int pivotElement, int rankOfPivotElement, int[] leftPartition, int[] rightPartition
){}

@Slf4j
public class NthElementSearch {

    @Contract("_ -> new")
    private @NotNull PartitionData performPartitionWithRandomPivot(int @NonNull [] inputArray) {

        if (inputArray.length == 0)
            throw new IllegalStateException("Partition cannot happen with less than no elements");

        if (inputArray.length == 1)
            return new PartitionData(inputArray[0], 0, new int[0], new int[0]);

        int [] inputArrayCopy = Arrays.copyOf(inputArray, inputArray.length);

        int pivot = ThreadLocalRandom.current().nextInt(inputArrayCopy.length);
        int pivotElement = inputArrayCopy[pivot];

        List<Integer> leftPartition = new ArrayList<>();
        List<Integer> rightPartition = new ArrayList<>();

        Arrays.stream(inputArrayCopy).forEach(digit -> {
            if (digit < pivotElement)
                leftPartition.add(digit);
            else if (digit > pivotElement)
                rightPartition.add(digit);
        });

        return new PartitionData(
                pivotElement,
                leftPartition.size(), // rank of pivot element cause the pivot elem sits at left partition + 1 cell
                leftPartition.stream().mapToInt(i -> i).toArray(),
                rightPartition.stream().mapToInt(i -> i).toArray()
        );
    }

    public @Nullable Integer search(int @NonNull [] inputArray, int nthSmallestElementToSearch) {

        int zeroBasedNthSmallestElementToSearch = nthSmallestElementToSearch - 1;

        if (nthSmallestElementToSearch > inputArray.length)
            throw new IllegalStateException("Nth smallest element to search cannot exceed array size");

        PartitionData partitionData = performPartitionWithRandomPivot(inputArray);
        int rankOfPivotElement = partitionData.rankOfPivotElement();

        if (zeroBasedNthSmallestElementToSearch == rankOfPivotElement)
            return partitionData.pivotElement();
        else if (zeroBasedNthSmallestElementToSearch < rankOfPivotElement)
            return search(partitionData.leftPartition(), nthSmallestElementToSearch);
        else
            return search(partitionData.rightPartition(), zeroBasedNthSmallestElementToSearch - rankOfPivotElement);
    }

    static void main() {
        NthElementSearch search = new NthElementSearch();

        int[] inputArray = {6, 7, 2, 1, 3, 9, 12, 15, 4, 10, 21};
        int nthSmallestElementToSearch = 7;
        log.info("The {}th smallest element in {} is: {}", nthSmallestElementToSearch, inputArray, search.search(inputArray, nthSmallestElementToSearch));
    }
}
