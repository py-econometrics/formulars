//! Greedy selection of linearly independent columns
//!
//! A column is a product of factors. A categorical factor is a function of one variable's levels,
//! and a numeric factor is an unknown. A generator is a product of indicators of the levels of
//! different variables and a monomial in the unknowns. Every column is a sum of generators.
//!
//! Generators are not linearly independent. Every row has one of the combinations of levels that a
//! term observed, so the indicator of a level is the sum of the observed combinations that have
//! this level, and the constant 1 is the sum of all of them. [`relations`] constructs these
//! equations.
//!
//! [`greedy_basis`] keeps each function that is linearly independent of the relations and of the
//! functions it kept before it, by Gaussian elimination. This is the greedy algorithm for the
//! matroid of linear independence (Edmonds 1971; Oxley, *Matroid Theory*, section 1.8).
//!
//! The kept columns can still be linearly dependent in the data: the relations of a term only
//! describe its own combinations of levels, and the values of numeric factors are not considered.
//!
//! [`Absorbed`] describes the generators that are in the span of a fixed effect. [`greedy_basis`]
//! removes them from every function before the elimination, so that it keeps only functions that
//! are also linearly independent of the absorbed generators.
//!
//! The arithmetic is modulo the prime p = 2⁶¹ − 1, so that the coefficients do not grow during
//! elimination (von zur Gathen and Gerhard, *Modern Computer Algebra*, section 5.5). A set of
//! functions that is linearly independent modulo p is linearly independent over the rationals. The
//! converse fails only if p divides every maximal minor of the set's integer coefficients. By
//! Hadamard's bound, an n × n minor of entries in {−1, 0, 1} is at most n^(n/2) in absolute value,
//! which is less than p for n ≤ 25.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Mul;

/// The prime that the arithmetic is modulo
const PRIME: u64 = (1 << 61) - 1;

/// A product of indicators of the levels of different variables and a monomial in the unknowns
#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
struct Generator {
    /// The (variable, level) pair of each indicator, sorted by variable
    levels: Vec<(usize, usize)>,
    /// The unknowns of the monomial, sorted and with repeats
    unknowns: Vec<usize>,
}

impl Generator {
    /// The product of `self` and `other`, or `None` if it is zero
    fn product(&self, other: &Self) -> Option<Self> {
        let mut levels = self.levels.clone();
        for &(variable, level) in &other.levels {
            match levels.binary_search_by_key(&variable, |&(variable, _)| variable) {
                Err(position) => levels.insert(position, (variable, level)),
                // No row has two different levels of the same variable
                Ok(position) if levels[position].1 != level => return None,
                Ok(_) => {}
            }
        }
        let mut unknowns = [self.unknowns.as_slice(), other.unknowns.as_slice()].concat();
        unknowns.sort_unstable();
        Some(Self { levels, unknowns })
    }

    /// The products of the unknowns and any of the indicators
    fn subproducts(&self) -> Vec<Self> {
        let mut products = vec![Self {
            levels: Vec::new(),
            unknowns: self.unknowns.clone(),
        }];
        for &level in &self.levels {
            for mut product in products.clone() {
                product.levels.push(level);
                products.push(product);
            }
        }
        products
    }
}

/// A linear combination of generators
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct Function {
    /// The nonzero coefficient of each generator, modulo [`PRIME`]
    coefficients: BTreeMap<Generator, u64>,
}

impl Function {
    /// The constant function 1
    pub(super) fn one() -> Self {
        Self {
            coefficients: BTreeMap::from([(Generator::default(), 1)]),
        }
    }

    /// The function that is 1 at the distinct levels `held` of `variable` and 0 at its other levels
    pub(super) fn levels(variable: usize, held: &[usize]) -> Self {
        let indicator = |&level| Generator {
            levels: vec![(variable, level)],
            unknowns: Vec::new(),
        };
        Self {
            coefficients: held.iter().map(|level| (indicator(level), 1)).collect(),
        }
    }

    /// The function that is the unknown `unknown`
    pub(super) fn unknown(unknown: usize) -> Self {
        let generator = Generator {
            levels: Vec::new(),
            unknowns: vec![unknown],
        };
        Self {
            coefficients: BTreeMap::from([(generator, 1)]),
        }
    }

    /// The function without the generators in `absorbed`
    fn without(&self, absorbed: &[Absorbed]) -> Self {
        let mut function = self.clone();
        function
            .coefficients
            .retain(|generator, _| !absorbed.iter().any(|effect| effect.contains(generator)));
        function
    }

    /// Multiplies every coefficient by the nonzero `factor`
    fn scale(&mut self, factor: u64) {
        for value in self.coefficients.values_mut() {
            *value = multiply(*value, factor);
        }
    }

    /// Adds `coefficient` times `generator`, and removes the generator if its coefficient becomes zero
    fn add(&mut self, generator: &Generator, coefficient: u64) {
        let sum = match self.coefficients.get(generator) {
            Some(&existing) => (existing + coefficient) % PRIME,
            None => coefficient,
        };
        if sum == 0 {
            self.coefficients.remove(generator);
        } else {
            self.coefficients.insert(generator.clone(), sum);
        }
    }
}

impl Mul for &Function {
    type Output = Function;

    fn mul(self, other: Self) -> Function {
        let mut product = Function::default();
        for (left, &a) in &self.coefficients {
            for (right, &b) in &other.coefficients {
                if let Some(generator) = left.product(right) {
                    product.add(&generator, multiply(a, b));
                }
            }
        }
        product
    }
}

/// The generators that a fixed effect absorbs
///
/// A fixed effect with an intercept absorbs every function of its group. A fixed effect with
/// loadings absorbs the product of each loading and every function of its group.
#[derive(Debug)]
pub(super) struct Absorbed {
    /// The variables in the group
    pub(super) variables: BTreeSet<usize>,
    /// The unknowns in the group
    pub(super) unknowns: BTreeSet<usize>,
    /// Whether the fixed effect has an intercept
    pub(super) intercept: bool,
    /// The unknowns that are loadings
    pub(super) loadings: BTreeSet<usize>,
}

impl Absorbed {
    fn contains(&self, generator: &Generator) -> bool {
        // The unknowns of `generator` that are not in the group
        let mut others = generator
            .unknowns
            .iter()
            .filter(|unknown| !self.unknowns.contains(unknown));
        let absorbs_unknowns = match (others.next(), others.next()) {
            (None, _) => self.intercept,
            (Some(unknown), None) => self.loadings.contains(unknown),
            (Some(_), Some(_)) => false,
        };
        absorbs_unknowns
            && generator
                .levels
                .iter()
                .all(|(variable, _)| self.variables.contains(variable))
    }
}

/// The functions that are zero in every row, given all `columns` of a term, including omitted ones
///
/// Each one is the sum of the columns' generators that contain a product of unknowns and
/// indicators, minus that product. Without the omitted columns, the sums would be incomplete.
pub(super) fn relations(columns: &[Function]) -> Vec<Function> {
    let mut sums = BTreeMap::<_, Function>::new();
    let generators = columns.iter().flat_map(|column| column.coefficients.keys());
    for generator in generators {
        for product in generator.subproducts() {
            sums.entry(product).or_default().add(generator, 1);
        }
    }
    for (product, sum) in &mut sums {
        sum.add(product, subtract(0, 1));
    }
    sums.into_values().collect()
}

/// The indices of the functions that are linearly independent of the kept functions before them,
/// of `relations`, and of the generators in `absorbed`
///
/// The kept functions, `relations` and the absorbed generators span the same space as `functions`,
/// `relations` and the absorbed generators. Of all smallest subsets of `functions` with this
/// property, the kept functions are the one that is first in the order of `functions`.
pub(super) fn greedy_basis(
    functions: &[Function],
    relations: &[Function],
    absorbed: &[Absorbed],
) -> Vec<usize> {
    let mut rows = BTreeMap::new();
    for relation in relations {
        insert(&mut rows, relation.without(absorbed));
    }
    let mut kept = Vec::new();
    for (index, function) in functions.iter().enumerate() {
        if insert(&mut rows, function.without(absorbed)) {
            kept.push(index);
        }
    }
    kept
}

/// Extends the span of `rows` by `function`, and returns whether it was linearly independent
///
/// The key of each row is its largest generator, which keeps the rows short.
fn insert(rows: &mut BTreeMap<Generator, Function>, mut function: Function) -> bool {
    while let Some((largest, &coefficient)) = function.coefficients.last_key_value() {
        let Some(row) = rows.get_mut(largest) else {
            let largest = largest.clone();
            function.scale(invert(coefficient));
            rows.insert(largest, function);
            return true;
        };
        // The shorter one becomes the row, which keeps later functions short
        let factor = if row.coefficients.len() > function.coefficients.len() {
            function.scale(invert(coefficient));
            std::mem::swap(row, &mut function);
            1
        } else {
            coefficient
        };
        for (generator, &value) in &row.coefficients {
            function.add(generator, subtract(0, multiply(factor, value)));
        }
    }
    false
}

/// `a - b` modulo [`PRIME`], for `a` and `b` less than [`PRIME`]
fn subtract(a: u64, b: u64) -> u64 {
    (a + PRIME - b) % PRIME
}

/// `a * b` modulo [`PRIME`], for `a` and `b` less than [`PRIME`]
fn multiply(a: u64, b: u64) -> u64 {
    ((u128::from(a) * u128::from(b)) % u128::from(PRIME)) as u64
}

/// The inverse of `a` modulo [`PRIME`], for nonzero `a` less than [`PRIME`], by Fermat's little theorem
fn invert(a: u64) -> u64 {
    let (mut base, mut exponent, mut result) = (a, PRIME - 2, 1);
    while exponent > 0 {
        if exponent & 1 == 1 {
            result = multiply(result, base);
        }
        base = multiply(base, base);
        exponent >>= 1;
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The function that is 1 at `level` of `variable`
    fn indicator(variable: usize, level: usize) -> Function {
        Function::levels(variable, &[level])
    }

    /// The relations if all combinations of the 3 levels of two variables are observed
    fn all_observed() -> Vec<Function> {
        let [a, b] = [0, 1].map(|variable| [0, 1, 2].map(|level| indicator(variable, level)));
        let observed = a.iter().flat_map(|a| b.iter().map(move |b| a * b));
        relations(&observed.collect::<Vec<_>>())
    }

    #[test]
    fn functions_that_depend_on_kept_ones_are_dropped() {
        let one = Function::one();
        let [a0, a1, a2] = [0, 1, 2].map(|level| indicator(0, level));
        let (b1, x) = (indicator(1, 1), Function::unknown(0));
        let mut relations = all_observed();
        relations.extend(all_observed().iter().map(|relation| relation * &x));
        for (functions, kept) in [
            (
                vec![one.clone(), a0.clone(), a1.clone(), a2.clone()],
                vec![0, 1, 2],
            ),
            (vec![one, a2.clone(), a1.clone(), a0.clone()], vec![0, 1, 2]),
            (
                vec![b1.clone(), &a0 * &b1, &a1 * &b1, &a2 * &b1],
                vec![0, 1, 2],
            ),
            (vec![&x * &a0, &x * &a1, &x * &a2, x], vec![0, 1, 2]),
        ] {
            assert_eq!(greedy_basis(&functions, &relations, &[]), kept);
        }
    }

    #[test]
    fn a_level_is_the_sum_of_its_observed_combinations() {
        let [a0, a1] = [0, 1].map(|level| indicator(0, level));
        let [b0, b1] = [0, 1].map(|level| indicator(1, level));
        let products = [&a0 * &b0, &a0 * &b1, &a1 * &b0, &a1 * &b1];
        let functions = [
            a1.clone(),
            &a1 * &b0,
            b1.clone(),
            &a0 * &b1,
            Function::one(),
        ];
        for (observed, kept) in [
            (&products[..], &[0, 1, 2, 4][..]),
            // `a1` is only observed with `b0`, and `b1` only with `a0`
            (&products[..3], &[0, 2, 4]),
        ] {
            assert_eq!(greedy_basis(&functions, &relations(observed), &[]), kept);
        }
    }

    #[test]
    fn functions_can_hold_at_several_levels() {
        let last_two = Function::levels(0, &[1, 2]);
        for [second, third] in [[1, 2], [2, 1]] {
            let functions = [last_two.clone(), indicator(0, second), indicator(0, third)];
            assert_eq!(greedy_basis(&functions, &all_observed(), &[]), [0, 1]);
        }
    }

    #[test]
    fn levels_exclude_each_other() {
        let [a0, a1, a2] = [0, 1, 2].map(|level| indicator(0, level));
        let functions = [&a0 * &a1, &a1 * &a2, a0.clone(), &a0 * &a0];
        assert_eq!(greedy_basis(&functions, &[], &[]), [2]);
    }

    #[test]
    fn products_of_unknowns_are_monomials() {
        let [x, z] = [0, 1].map(Function::unknown);
        let functions = [x.clone(), z.clone(), &x * &x, &x * &z, &z * &x];
        assert_eq!(greedy_basis(&functions, &[], &[]), [0, 1, 2, 3]);
    }

    #[test]
    fn coefficients_can_have_any_size() {
        // The functions that are 0 at one level have the determinant ±(count - 1)
        for count in 2..=8 {
            let mut functions = Vec::new();
            for zero in 0..count {
                let held = (0..count).filter(|&level| level != zero);
                functions.push(Function::levels(0, &held.collect::<Vec<_>>()));
            }
            functions.push(Function::one());
            let kept = (0..count).collect::<Vec<_>>();
            let observed = (0..count).map(|level| indicator(0, level));
            let relations = relations(&observed.collect::<Vec<_>>());
            assert_eq!(greedy_basis(&functions, &relations, &[]), kept);
        }
    }

    #[test]
    fn a_fixed_effect_absorbs_functions_of_its_group_times_at_most_one_loading() {
        let (a, b) = (indicator(0, 1), indicator(1, 1));
        let [g, x, z] = [0, 1, 2].map(Function::unknown);
        let functions = [
            Function::one(),
            &a * &g,
            &(&a * &g) * &x,
            &a * &b,
            &b * &x,
            z,
            &x * &x,
        ];
        for (intercept, kept) in [(true, &[3, 4, 5, 6][..]), (false, &[0, 1, 3, 4, 5, 6])] {
            // The group consists of variable 0 and `g`, and `x` is the loading
            let effect = Absorbed {
                variables: BTreeSet::from([0]),
                unknowns: BTreeSet::from([0]),
                intercept,
                loadings: BTreeSet::from([1]),
            };
            assert_eq!(greedy_basis(&functions, &[], &[effect]), kept);
        }
    }

    #[test]
    fn fixed_effects_absorb_functions_separately() {
        let (a, b) = (indicator(0, 1), indicator(1, 1));
        let effects = [0, 1].map(|variable| Absorbed {
            variables: BTreeSet::from([variable]),
            unknowns: BTreeSet::new(),
            intercept: true,
            loadings: BTreeSet::new(),
        });
        let functions = [a.clone(), b.clone(), &a * &b];
        assert_eq!(greedy_basis(&functions, &[], &effects), [2]);
    }
}
